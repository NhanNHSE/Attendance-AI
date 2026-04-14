import time
import threading
import redis as redis_lib
from src.configs.config import DEBUG_MODE, TRACK_STALE_TIMEOUT, REDIS_HOST, REDIS_PORT
from src.modules.common.logger import logger
from src.modules.common.metrics import metrics, state_logger
from src.modules.deepstream.core.models import DetectedFace
from src.modules.deepstream.components.utils import PYDS_AVAILABLE, extract_embedding_from_obj, detection_queue

if PYDS_AVAILABLE:
    import pyds

# GStreamer initialization
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst


# ============================================
# Track Name Cache (synced from Redis)
# ============================================
class TrackNameCache:
    """
    Background sync of recognized track names from Redis.
    Consumer writes: HSET icare:track_names "{cam_id}:{track_id}" "{name}"
    Probe reads: local cache updated every SYNC_INTERVAL seconds.
    """
    SYNC_INTERVAL = 0.5  # seconds

    def __init__(self):
        self._cache = {}  # {(cam_id, track_id): name}
        self._lock = threading.Lock()
        self._running = False
        self._redis = None

    def start(self):
        """Start background sync thread."""
        self._running = True
        t = threading.Thread(target=self._sync_loop, daemon=True)
        t.start()

    def stop(self):
        self._running = False

    def get_name(self, camera_id, track_id):
        """Get recognized name for a track. Returns None if not recognized."""
        with self._lock:
            return self._cache.get((camera_id, track_id))

    def _sync_loop(self):
        """Periodically fetch names from Redis hash."""
        while self._running:
            try:
                if self._redis is None:
                    self._redis = redis_lib.Redis(
                        host=REDIS_HOST, port=REDIS_PORT,
                        socket_timeout=1, socket_connect_timeout=2
                    )

                raw = self._redis.hgetall("icare:track_names")
                new_cache = {}
                for key, val in raw.items():
                    try:
                        parts = key.decode().split(":")
                        cam_id = int(parts[0])
                        track_id = int(parts[1])
                        name = val.decode()
                        new_cache[(cam_id, track_id)] = name
                    except (ValueError, IndexError):
                        pass

                with self._lock:
                    self._cache = new_cache

            except Exception:
                # Redis unavailable — keep old cache
                pass

            time.sleep(self.SYNC_INTERVAL)


# Global singleton
_name_cache = TrackNameCache()


def start_name_cache():
    """Call once at pipeline startup."""
    _name_cache.start()


def osd_sink_pad_buffer_probe(pad, info, u_data):
    """
    Probe function to extract embeddings from sgie output.
    Called for each frame after sgie (w600k_r50) inference.
    
    Reads 512-dim embedding directly from GPU tensor meta
    instead of cropping face + JPEG encoding.
    
    Also updates OSD display text with recognized names from Redis cache.
    """
    if not PYDS_AVAILABLE:
        return Gst.PadProbeReturn.OK
    
    # Log progress every 100 frames
    frame_count_metric = metrics.get_counter('total_frames')
    if frame_count_metric > 0 and frame_count_metric % 100 == 0:
        logger.info(f"[PROGRESS] Processed {frame_count_metric} frames, queue size: {detection_queue.qsize()}")

    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK
    
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    if not batch_meta:
        return Gst.PadProbeReturn.OK
    
    l_frame = batch_meta.frame_meta_list
    camera_manager = u_data.get('camera_manager')
    track_update_interval = u_data.get('track_update_interval', 10.0)
    last_track_update = u_data.get('last_track_update', {})
    
    frame_count = 0
    total_objects = 0
    new_tracks = 0
    updated_tracks = 0
    skipped_tracks = 0
    embedding_ok = 0
    embedding_fail = 0
    current_time = time.time()
    
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break
        
        frame_count += 1
        
        # Get source ID (camera index)
        source_id = frame_meta.source_id
        camera = camera_manager.get_camera(source_id + 1) if camera_manager else None
        
        if not camera:
            camera_id = source_id + 1
            meeting_id = 1
        else:
            camera_id = camera.id
            meeting_id = camera.meeting_id
        
        # Count objects in this frame
        num_objects = frame_meta.num_obj_meta
        total_objects += num_objects
        
        # Iterate through tracked objects
        l_obj = frame_meta.obj_meta_list
        
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break
            
            # Check if it's a face (class_id = 0)
            if obj_meta.class_id == 0:
                # Get track ID from nvtracker
                track_id = obj_meta.object_id
                
                # ===== OSD: Update display text with recognized name =====
                recognized_name = _name_cache.get_name(camera_id, track_id)
                if recognized_name:
                    display_text = f"{recognized_name}"
                    # Set text on OSD
                    py_nvosd_text_params = obj_meta.text_params
                    py_nvosd_text_params.display_text = display_text
                    py_nvosd_text_params.x_offset = int(obj_meta.rect_params.left)
                    py_nvosd_text_params.y_offset = max(0, int(obj_meta.rect_params.top) - 10)
                    py_nvosd_text_params.font_params.font_name = "Serif"
                    py_nvosd_text_params.font_params.font_size = 12
                    py_nvosd_text_params.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)  # White
                    py_nvosd_text_params.set_bg_clr = 1
                    py_nvosd_text_params.text_bg_clr.set(0.0, 0.6, 0.0, 0.7)  # Green bg
                
                # Create unique key for track (camera + track_id)
                track_key = (camera_id, track_id)
                
                # Determine if this track should be processed
                last_update = last_track_update.get(track_key, 0)
                time_since_update = current_time - last_update
                
                is_new_track = (last_update == 0)
                should_update = True  # is_new_track or (time_since_update >= track_update_interval)
                
                if should_update:
                    # Handle confidence
                    confidence = obj_meta.confidence
                    if confidence < 0:
                        confidence = obj_meta.tracker_confidence if hasattr(obj_meta, 'tracker_confidence') else 0.0
                    
                    rect = obj_meta.rect_params
                    x1 = int(rect.left)
                    y1 = int(rect.top)
                    x2 = int(rect.left + rect.width)
                    y2 = int(rect.top + rect.height)
                    
                    # Extract embedding from sgie tensor output (zero-copy from GPU)
                    embedding = extract_embedding_from_obj(obj_meta)
                    
                    if embedding is not None:
                        detected_face = DetectedFace(
                            camera_id=camera_id,
                            meeting_id=meeting_id,
                            bbox=(x1, y1, x2, y2),
                            confidence=confidence,
                            embedding=embedding,
                            track_id=track_id,
                            is_new_track=is_new_track
                        )
                        detection_queue.put(detected_face)
                        
                        # Update last track time
                        last_track_update[track_key] = current_time
                        
                        if is_new_track:
                            new_tracks += 1
                        else:
                            updated_tracks += 1
                        embedding_ok += 1
                    else:
                        embedding_fail += 1
                else:
                    skipped_tracks += 1
            
            try:
                l_obj = l_obj.next
            except StopIteration:
                break
        
        try:
            l_frame = l_frame.next
        except StopIteration:
            break
    
    # Clean up old tracks
    stale_keys = [k for k, v in last_track_update.items() if current_time - v > TRACK_STALE_TIMEOUT]
    for key in stale_keys:
        del last_track_update[key]
    
    # Update metrics
    metrics.increment('total_frames', frame_count)
    metrics.increment('total_detections', total_objects)
    metrics.increment('total_new_tracks', new_tracks)
    metrics.increment('total_updated_tracks', updated_tracks)
    metrics.increment('total_skipped_tracks', skipped_tracks)
    metrics.set_gauge('active_tracks', len(last_track_update))
    metrics.set_gauge('queue_size', detection_queue.qsize())
    metrics.tick('detection')
    
    # Periodic metrics logging
    state_logger.maybe_log()
    
    # Log only when there are new or updated tracks
    if DEBUG_MODE or new_tracks > 0 or updated_tracks > 0:
        logger.info(
            f"[STATS] Probe: frames={frame_count}, objects={total_objects}, "
            f"new={new_tracks}, updated={updated_tracks}, skipped={skipped_tracks}, "
            f"emb_ok={embedding_ok}, emb_fail={embedding_fail}, "
            f"queue={detection_queue.qsize()}, active_tracks={len(last_track_update)}"
        )
    
    return Gst.PadProbeReturn.OK
