#!/usr/bin/env python3
"""
RTSP Server for DeepStream Output
==================================
Receives UDP stream from DeepStream pipeline and serves via RTSP.
View with VLC: rtsp://<jetson_ip>:8554/ds-output

Usage:
    python3 rtsp_server.py  (run in parallel with stream_manager_nvinfer.py)
"""

import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import Gst, GstRtspServer, GLib
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("RTSPServer")

RTSP_PORT = 8554
UDP_PORT = 5400


class RTSPServer:
    def __init__(self):
        Gst.init(None)
        
        self.server = GstRtspServer.RTSPServer.new()
        self.server.set_service(str(RTSP_PORT))
        
        # Create mount point
        mounts = self.server.get_mount_points()
        
        # Factory for the stream
        factory = GstRtspServer.RTSPMediaFactory.new()
        factory.set_launch(
            f"( udpsrc port={UDP_PORT} caps=\"application/x-rtp,media=video,encoding-name=H264\" "
            "! rtph264depay ! h264parse ! rtph264pay name=pay0 pt=96 )"
        )
        factory.set_shared(True)
        
        mounts.add_factory("/ds-output", factory)
        
        self.server.attach(None)
        logger.info(f"✅ RTSP Server started")
        logger.info(f"📺 View with VLC: rtsp://<jetson_ip>:{RTSP_PORT}/ds-output")
    
    def run(self):
        loop = GLib.MainLoop()
        try:
            loop.run()
        except KeyboardInterrupt:
            logger.info("Stopping RTSP server...")


if __name__ == "__main__":
    server = RTSPServer()
    server.run()
