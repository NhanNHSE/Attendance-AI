#pragma once
#include <string>
#include <memory>
#include <opencv2/opencv.hpp>

typedef struct _GstElement GstElement;

namespace cap
{
    class GStreamerCapture
    {
    public:
        // Cấu hình Gstreamer
        struct Options
        {
            std::string pipeline; // nếu rỗng → buildDefaultPipeline() theo platform
            int width = 0;
            int height = 0;
            int fps = 0;
            bool print_pipeline = true; // in pipeline ra console
            int gst_debug_level = -1;   // -1 = giữ nguyên; 2–4: debug GStreamer
        };

        GStreamerCapture();
        explicit GStreamerCapture(const Options &opt);
        ~GStreamerCapture();

        // Không cho copy để tránh double-free GStreamer object
        GStreamerCapture(const GStreamerCapture &) = delete;
        GStreamerCapture &operator=(const GStreamerCapture &) = delete;

        // Cho phép move
        GStreamerCapture(GStreamerCapture &&other) noexcept;
        GStreamerCapture &operator=(GStreamerCapture &&other) noexcept;

        bool open(const Options &opt);
        bool isOpened() const noexcept
        {
            return pipeline_ != nullptr && appsink_ != nullptr && playing_;
        }

        bool start();

        void stop();
        void release();
        bool read(cv::Mat &out_bgr, int timeout_ms = 100);

        static std::string buildDefaultPipeline(
            const std::string &src_hint = "",
            int width = 0,
            int height = 0,
            int fps = 0);

        static bool hasElement(const char *name);

    private:
        // Con trỏ đối tượng GStreamer
        GstElement *pipeline_{nullptr};
        GstElement *appsink_{nullptr};
        bool playing_{false};

        // Lưu lại các tuỳ chọn mở để debug
        Options opt_;
        std::string pipeline_str_;

        // heplers
        bool ensureGstInited(int debug_level);
        bool createPipelineFromString(const std::string &pipeline);
        bool waitInitialPrerollOrError(int64 timeout_ns);
        static void printGstError(void *gst_message); // tránh phải include <gst/gst.h> ở header
    };

} // namespace cap