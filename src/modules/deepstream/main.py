#!/usr/bin/env python3
import sys
import signal

from src.configs.config import NUM_PUBLISHERS, API_BASE_URL, print_config_summary
from src.modules.common.logger import logger
from src.modules.common.metrics import metrics
from src.modules.deepstream.components.camera_source import CameraManager
from src.modules.deepstream.integrations.redis_publisher import RedisPublisher
from src.modules.deepstream.core.pipeline import DeepStreamNvinferPipeline

class DeepStreamApp:
    """Main application orchestrator"""
    
    def __init__(self):
        self.camera_manager = CameraManager(API_BASE_URL)
        self.pipeline = None
        self.publishers = []
    
    def run(self):
        logger.info("=" * 60)
        logger.info("   DeepStream Engine Standalone Component")
        logger.info("=" * 60)
        
        print_config_summary()
        
        cameras = self.camera_manager.load_cameras()
        if not cameras:
            logger.error("No cameras found!")
            return
        
        logger.info(f"[OK] Loaded {len(cameras)} cameras")
        metrics.set_gauge('active_cameras', len(cameras))
        
        for i in range(NUM_PUBLISHERS):
            pub = RedisPublisher(i)
            pub.start()
            self.publishers.append(pub)
        
        self.pipeline = DeepStreamNvinferPipeline(cameras, self.camera_manager)
        
        try:
            self.pipeline.start()
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self.stop()
    
    def stop(self):
        logger.info("Shutting down...")
        import logging
        metrics.log_summary(logging.INFO)
        
        if self.pipeline:
            self.pipeline.stop()
        
        for pub in self.publishers:
            pub.join_graceful(timeout=5.0)

if __name__ == "__main__":
    def signal_handler(sig, frame):
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    app = DeepStreamApp()
    app.run()
