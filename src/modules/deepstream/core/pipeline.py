import os
from typing import List, Dict, Optional

from src.modules.common.logger import logger
from src.modules.common.metrics import metrics
from src.configs.config import STREAM_WIDTH, STREAM_HEIGHT, RTSP_LATENCY
from src.modules.deepstream.core.models import CameraConfig
from src.modules.deepstream.components.camera_source import CameraManager
from src.modules.deepstream.components.utils import detection_queue
from src.modules.deepstream.core.probe import osd_sink_pad_buffer_probe, start_name_cache

import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import Gst, GLib, GstRtspServer

class DeepStreamNvinferPipeline:
    """
    Multi-source DeepStream pipeline with nvinfer for face detection.
    
    Pipeline structure:
    [source0] → [nvstreammux] → [nvinfer] → [nvtracker] → [nvinfer sgie] → [nvvidconv] → [osd] → [enc] → [rtsp]
    """
    
    def __init__(self, cameras: List[CameraConfig], camera_manager: CameraManager):
        self.cameras = cameras
        self.camera_manager = camera_manager
        self.pipeline: Optional[Gst.Pipeline] = None
        self.loop: Optional[GLib.MainLoop] = None
        self.is_running = False
        
        # Get src_dir
        src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        
        # configs
        self.nvinfer_config = os.path.join(src_dir, "modules/deepstream/configs/config_infer_primary_yolov11.txt")
        self.tracker_config = os.path.join(src_dir, "modules/deepstream/configs/tracker_config.txt")
        self.sgie_config = os.path.join(src_dir, "modules/deepstream/configs/config_infer_secondary_w600k.txt")
        
        self.track_update_interval = 3.0
        self._last_track_update: Dict[int, float] = {}
    
    def _create_element(self, element_type: str, name: str) -> Gst.Element:
        element = Gst.ElementFactory.make(element_type, name)
        if not element:
            raise RuntimeError(f"Failed to create element: {element_type}")
        return element
    
    def build_pipeline(self):
        logger.info("Building DeepStream nvinfer pipeline...")
        Gst.init(None)
        self.pipeline = Gst.Pipeline.new("deepstream-nvinfer")
        
        streammux = self._create_element("nvstreammux", "stream-muxer")
        streammux.set_property("batch-size", len(self.cameras))
        streammux.set_property("width", STREAM_WIDTH)
        streammux.set_property("height", STREAM_HEIGHT)
        streammux.set_property("batched-push-timeout", 40000)
        streammux.set_property("live-source", 1)
        self.pipeline.add(streammux)
        
        for idx, camera in enumerate(self.cameras):
            source_bin = self._create_source_bin(idx, camera)
            if source_bin:
                self.pipeline.add(source_bin)
                srcpad = source_bin.get_static_pad("src")
                sinkpad = streammux.get_request_pad(f"sink_{idx}")
                if srcpad and sinkpad:
                    ret = srcpad.link(sinkpad)
                    if ret == Gst.PadLinkReturn.OK:
                        logger.info(f"[OK] Camera {camera.id} ({camera.name}) linked")
                    else:
                        logger.error(f"[ERROR] Camera {camera.id} link FAILED: {ret}")
        
        pgie = self._create_element("nvinfer", "primary-inference")
        pgie.set_property("config-file-path", self.nvinfer_config)
        self.pipeline.add(pgie)
        
        tracker = self._create_element("nvtracker", "tracker")
        tracker.set_property("ll-lib-file", "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so")
        tracker.set_property("ll-config-file", self.tracker_config)
        tracker.set_property("tracker-width", 640)
        tracker.set_property("tracker-height", 480)
        tracker.set_property("gpu-id", 0)
        tracker.set_property("display-tracking-id", 1)
        self.pipeline.add(tracker)
        
        sgie = self._create_element("nvinfer", "secondary-inference")
        sgie.set_property("config-file-path", self.sgie_config)
        self.pipeline.add(sgie)
        
        nvvidconv = self._create_element("nvvideoconvert", "convertor")
        self.pipeline.add(nvvidconv)

        caps_rgba = self._create_element("capsfilter", "caps-rgba")
        caps_rgba.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=RGBA"))
        self.pipeline.add(caps_rgba)
        
        tiler = self._create_element("nvmultistreamtiler", "tiler")
        tiler.set_property("rows", 2)
        tiler.set_property("columns", 2)
        tiler.set_property("width", 1920)
        tiler.set_property("height", 1080)
        tiler.set_property("gpu-id", 0)
        self.pipeline.add(tiler)
        
        nvosd = self._create_element("nvdsosd", "onscreendisplay")
        nvosd.set_property("process-mode", 2)
        nvosd.set_property("display-text", 0)
        self.pipeline.add(nvosd)
        
        converter_postosd = self._create_element("nvvideoconvert", "convertor-postosd")
        self.pipeline.add(converter_postosd)
        
        caps = self._create_element("capsfilter", "capsfilter")
        caps.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=I420"))
        self.pipeline.add(caps)
        
        encoder = self._create_element("nvv4l2h264enc", "encoder")
        encoder.set_property("bitrate", 4000000)
        self.pipeline.add(encoder)
        
        rtppay = self._create_element("rtph264pay", "rtppay")
        rtppay.set_property("config-interval", 1)
        self.pipeline.add(rtppay)
        
        udpsink = self._create_element("udpsink", "udpsink")
        udpsink.set_property("host", "127.0.0.1")
        udpsink.set_property("port", 5400)
        udpsink.set_property("sync", 0)
        udpsink.set_property("async", 0)
        udpsink.set_property("buffer-size", 5242880)
        self.pipeline.add(udpsink)
        
        streammux.link(pgie)
        pgie.link(tracker)
        tracker.link(sgie)
        sgie.link(nvvidconv)
        nvvidconv.link(caps_rgba)
        caps_rgba.link(tiler)
        tiler.link(nvosd)
        nvosd.link(converter_postosd)
        converter_postosd.link(caps)
        caps.link(encoder)
        encoder.link(rtppay)
        rtppay.link(udpsink)
        
        tiler_sink_pad = tiler.get_static_pad("sink")
        if tiler_sink_pad:
            tiler_sink_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                osd_sink_pad_buffer_probe,
                {
                    "camera_manager": self.camera_manager,
                    "track_update_interval": self.track_update_interval,
                    "last_track_update": self._last_track_update
                }
            )
        
        self._start_rtsp_server()
        logger.info("[OK] Pipeline built with RTSP output: rtsp://localhost:8554/ds-output")
    
    def _start_rtsp_server(self):
        try:
            server = GstRtspServer.RTSPServer.new()
            server.props.service = "8554"
            server.attach(None)
            
            factory = GstRtspServer.RTSPMediaFactory.new()
            factory.set_launch(
                '( udpsrc name=pay0 port=5400 buffer-size=524288 '
                'caps="application/x-rtp, media=video, clock-rate=90000, '
                'encoding-name=(string)H264, payload=96" )'
            )
            factory.set_shared(True)
            server.get_mount_points().add_factory("/ds-output", factory)
            
            logger.info("[OK] RTSP Server started on port 8554")
        except Exception as e:
            logger.warning(f"[WARNING] Could not start RTSP server: {e}")
    
    def _create_source_bin(self, index: int, camera: CameraConfig) -> Optional[Gst.Bin]:
        bin_name = f"source-bin-{index}"
        source_bin = Gst.Bin.new(bin_name)
        
        uri_decode = self._create_element("uridecodebin", f"uri-decode-{index}")
        uri_decode.set_property("uri", camera.rtsp_url)
        
        def on_source_setup(element, source):
            if source.get_factory().get_name() == "rtspsrc":
                source.set_property("protocols", 4)
                source.set_property("latency", RTSP_LATENCY)
                source.set_property("drop-on-latency", True)
        uri_decode.connect("source-setup", on_source_setup)
        
        nvvidconv = self._create_element("nvvideoconvert", f"nvvidconv-{index}")
        capsfilt = self._create_element("capsfilter", f"capsfilt-{index}")
        caps = Gst.Caps.from_string("video/x-raw(memory:NVMM)")
        capsfilt.set_property("caps", caps)
        
        source_bin.add(uri_decode)
        source_bin.add(nvvidconv)
        source_bin.add(capsfilt)
        
        nvvidconv.link(capsfilt)
        
        bin_pad = capsfilt.get_static_pad("src")
        ghost_pad = Gst.GhostPad.new("src", bin_pad)
        source_bin.add_pad(ghost_pad)
        
        def on_pad_added(src, pad, target=nvvidconv):
            caps = pad.get_current_caps()
            if not caps: return
            media_type = caps.get_structure(0).get_name()
            if media_type.startswith("video"):
                sink_pad = target.get_static_pad("sink")
                if sink_pad.is_linked(): return
                pad.link(sink_pad)
        uri_decode.connect("pad-added", on_pad_added)
        
        return source_bin

    def _on_bus_message(self, bus, message):
        msg_type = message.type
        if msg_type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            src_name = message.src.get_name() if message.src else "unknown"
            logger.error(f"Pipeline error from '{src_name}': {err.message}")
            if any(k in src_name for k in ["source", "uridecodebin", "rtspsrc", "src_"]):
                logger.warning(f"[CAMERA] Source '{src_name}' disconnected. Retrying...")
            else:
                self.stop()
        elif msg_type == Gst.MessageType.EOS:
            self.stop()
        return True

    def start(self):
        if not self.pipeline:
            self.build_pipeline()
        
        # Start background sync of recognized names for OSD overlay
        start_name_cache()
        logger.info("[OSD] Track name cache started (Redis → OSD sync)")
        
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)
        
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            return False
            
        self.is_running = True
        
        last_frame_count = [0]
        def check_pipeline_health():
            if not self.is_running: return False
            frame_count = metrics.get_counter('total_frames')
            queue_size = detection_queue.qsize()
            frames_delta = frame_count - last_frame_count[0]
            fps = frames_delta / 10.0
            last_frame_count[0] = frame_count
            logger.info(f"[HEALTH] {fps:.1f} fps | Queue: {queue_size}")
            return True
            
        GLib.timeout_add_seconds(10, check_pipeline_health)
        
        self.loop = GLib.MainLoop()
        try:
            self.loop.run()
        except KeyboardInterrupt:
            self.stop()
        return True

    def stop(self):
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        if self.loop:
            self.loop.quit()
        self.is_running = False
