#include "capture/capture_gst.hpp"
#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    cap::GStreamerCapture::Options opt;
    // opt.pipeline = cap::GStreamerCapture::buildDefaultPipeline("rtsp://user:pass@ip:554/...", 1280, 720, 30);
    opt.width = 1280; opt.height = 720; opt.fps = 30;
    opt.gst_debug_level = 3;

    cap::GStreamerCapture cap_gst;
    if (!cap_gst.open(opt)) {
        std::cerr << "Open camera failed!\n";
        return 1;
    }

    cv::namedWindow("Camera", cv::WINDOW_NORMAL);
    while (true) {
        cv::Mat frame;
        if (cap_gst.read(frame, 100)) {
            cv::putText(frame, "GStreamer appsink (BGR)",
                        {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {0,255,0}, 2);
            cv::imshow("Camera", frame);
        }
        if (cv::waitKey(1) == 27) break; // ESC
    }
    return 0;
}
