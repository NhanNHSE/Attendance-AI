/*
Triển khai GStreamerCapture
- Khởi tạo GStreamer (gst_init_once)
- Build hoặc parse pipeline
- Kéo frame từ appsink → cv::Mat BGR
- Thiết kế thread-safe ở mức sử dụng tuần tự (không chia sẻ instance giữa nhiều thread đọc)
*/

#include <mutex>
#include <atomic>
#include <cstdio>
#include <gst/gst.h>
#include <gst/app/gstappsink.h>

#include <capture/capture_gst.hpp>

namespace cap
{

    // --- gst_init_once ----------------------------------------------------------
    // Đảm bảo gst_init chỉ chạy 1 lần trong toàn process.
    static void gst_init_once(int debug_level)
    {
        static std::once_flag once;
        // std::call_once(flag, hàm)
        std::call_once(once, [debug_level]()
                       {
            int argc= 0; char** argv = nullptr;
            gst_init(&argc, &argv);

            if (debug_level >= 0) {
                std::string lv = std::to_string(debug_level);
                g_setenv("GST_DEBUG", lv.c_str(), TRUE);
            } });
    }

    // --- Small helpers (local) --------------------------------------------------
    static bool _has_element(const char *name)
    {
        GstElementFactory *f = gst_element_factory_find(name);
        if (f)
        {
            gst_object_unref(f);
            return true;
        }
        return false;
    }

    bool GStreamerCapture::hasElement(const char *name)
    {
        return _has_element(name);
    }

    void GStreamerCapture::printGstError(void *_msg)
    {
        auto *msg = static_cast<GstMessage *>(_msg);
        GError *err = nullptr;
        gchar *dbg = nullptr;
        gst_message_parse_error(msg, &err, &dbg);
        g_printerr("GST ERROR: %s\nDETAILs: %s\n",
                   err ? err->message : "(null)", dbg ? dbg : "(null)");

        if (err)
            g_error_free(err);
        if (dbg)
            g_free(dbg);
    }

    // Xây dựng pipeline mặc định:
    // - Nếu src_hint là RTSP → rtspsrc ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! appsink
    // - Nếu không: chọn mfvideosrc (Win10+), nếu không có thì dshowsrc, nếu vẫn không có thì autovideosrc
    // - Thêm queue leaky=2 + max-buffers=1 để giảm độ trễ
    // - appsink: drop=true, sync=false để không chặn pipeline khi UI chậm

    std::string GStreamerCapture::buildDefaultPipeline(const std::string &src_hint, int width, int height, int fps)
    {

        // Phần,Ý nghĩa
        // rtspsrc latency=0,Giảm độ trễ
        // rtpjitterbuffer,Xử lý gói tin bị delay
        // rtph264depay,Tách H.264 từ RTP
        // h264parse,Phân tích header H.264
        // avdec_h264,Giải mã video (CPU)
        // videoconvert,Chuyển sang BGR
        // queue leaky=2 max-size-buffers=1,Bỏ frame cũ nếu trễ → tránh lag
        // appsink ... drop=true,Chỉ giữ 1 frame mới nhất
        const bool is_rtsp = (!src_hint.empty() && (src_hint.rfind("rtsp://", 0) == 0 || src_hint.rfind("rtsps://", 0) == 0));
        char caps_buf[128] = {0};

        if (width > 0 && height > 0 && fps > 0)
        {
            std::snprintf(caps_buf, sizeof(caps_buf), "video/x-raw,width=%d,height=%d,framerate=%d/1,format=BGR", width, height, fps);
        }
        else if (width > 0 && height > 0)
        {
            std::snprintf(caps_buf, sizeof(caps_buf), "video/x-raw,width=%d,height=%d,format=BGR", width, height);
        }
        else if (fps > 0)
        {
            std::snprintf(caps_buf, sizeof(caps_buf), "video/x-raw,framerate=%d/1,format=BGR", fps);
        }
        else
        {
            std::snprintf(caps_buf, sizeof(caps_buf), "video/x-raw,format=BGR");
        }

        if (is_rtsp)
        {
            // Lưu ý: nhiều camera trả H.264/H.265 → nên decodebin hoặc nhánh cụ thể như bên dưới
            // rtspsrc latency=0 giúp giảm trễ; protocols/rtph264depay/h264parse/avdec_h264 là đường đi thường gặp
            return "rtspsrc location=" + src_hint + " latency=0 ! "
                                                    "rtpjitterbuffer drop-on-late=true ! "
                                                    "rtph264depay ! h264parse ! avdec_h264 ! "
                                                    "videoconvert n-threads=4 ! " +
                   std::string(caps_buf) + " ! "
                                           "queue leaky=2 max-size-buffers=1 ! "
                                           "appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false";
        }

        std::string src;
        if (_has_element("mfvideosrc"))
        {
            src = "mfvideosrc device-index=0";
        }
        else if (_has_element("dshowsrc"))
        {
            src = "dshowsrc";
        }
        else
        {
            src = "autovideosrc";
        }

        return src + " ! "
                     "queue leaky=2 max-size-buffers=1 ! "
                     "decodebin ! "
                     "videoconvert n-threads=4 ! " +
               std::string(caps_buf) + " ! "
                                       "queue leaky=2 max-size-buffers=1 ! "
                                       "appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false";
    }

    GStreamerCapture::GStreamerCapture() {}
    GStreamerCapture::GStreamerCapture(const Options &opt)
    {
        open(opt);
    }

    GStreamerCapture::~GStreamerCapture()
    {
        release();
    }

    GStreamerCapture::GStreamerCapture(GStreamerCapture &&other) noexcept
    {
        pipeline_ = other.pipeline_;
        other.pipeline_ = nullptr;
        appsink_ = other.appsink_;
        other.appsink_ = nullptr;
        playing_ = other.playing_;
        other.playing_ = false;
        opt_ = std::move(other.opt_);
        pipeline_str_ = std::move(other.pipeline_str_);
    }

    // Class& operator=(Class&& other) noexcept { ... }
    GStreamerCapture &GStreamerCapture::operator=(GStreamerCapture &&other) noexcept
    {
        if (this != &other)
        {
            // ← BƯỚC 1: Tránh tự gán (a = std::move(a))
            //  this: con trỏ đến đối tượng hiện tại
            // &other: địa chỉ của đối tượng bị cướp
            // Nếu bằng nhau → bỏ qua, tránh lỗi
            release();
            pipeline_ = other.pipeline_;
            other.pipeline_ = nullptr;
            appsink_ = other.appsink_;
            other.appsink_ = nullptr;
            playing_ = other.playing_;
            other.playing_ = false;
            opt_ = std::move(other.opt_);
            pipeline_str_ = std::move(other.pipeline_str_);
        }
        return *this;
    }

    bool GStreamerCapture::ensureGstInited(int debug_level)
    {
        gst_init_once(debug_level);
        return true;
    }

    bool GStreamerCapture::createPipelineFromString(const std::string &pipeline)
    {
        GError *err = nullptr;

        // gst_parse_launch: "biên dịch" chuỗi pipeline thành đối tượng GStreamer
        // pipeline.c_str() → chuyển std::string → const char*
        // &err → nếu lỗi, GStreamer ghi thông tin vào err

        GstElement *pipe = gst_parse_launch(pipeline.c_str(), &err);
        if (!pipe)
        {
            g_printerr("gst_parse_launch failed: %s\n", err ? err->message : "(null)");
            if (err)
                g_error_free(err);
            return false;
        }
        // std::cout << std::endl << "pipe: " << pipe << std::endl;

        // GST_BIN(pipe) → ép pipe thành bin (container chứa các element)
        // gst_bin_get_by_name(..., "sink") → tìm element có tên name=sink
        // Lấy appsink để sau này gọi gst_app_sink_pull_sample()
        GstElement *sink = gst_bin_get_by_name(GST_BIN(pipe), "sink");

        if (!sink)
        {
            g_printerr("appsink 'sink' not found in pipeline.\n");
            gst_object_unref(pipe);
            return false;
        }

        pipeline_ = pipe;
        appsink_ = sink;
        return true;
    }

    bool GStreamerCapture::waitInitialPrerollOrError(int64_t timeout_ns)
    {
        // "hộp thư" của pipeline
        // Mọi sự kiện (lỗi, trạng thái, EOS…) đều gửi qua bus
        GstBus *bus = gst_element_get_bus(pipeline_);

        // gst_bus_timed_pop_filtered: Đợi tối đa timeout_ns nano giây
        // Chỉ nhận 3 loại tin nhắn:
        // GST_MESSAGE_ERROR: Lỗi (camera không mở, plugin thiếu…)
        // GST_MESSAGE_STATE_CHANGED: Trạng thái thay đổi (NULL → READY → PLAYING)
        // GST_MESSAGE_EOS: Kết thúc stream (End Of Stream)
        GstMessage *msg = gst_bus_timed_pop_filtered(
            bus, timeout_ns,
            (GstMessageType)(GST_MESSAGE_ERROR | GST_MESSAGE_STATE_CHANGED | GST_MESSAGE_EOS));

        bool ok = true;
        if (msg)
        {
            switch (GST_MESSAGE_TYPE(msg))
            {
            case GST_MESSAGE_ERROR:
                printGstError(msg);
                ok = false;
                break;
            case GST_MESSAGE_EOS:
                g_printerr("Pipeline got EOS during start.\n");
                ok = false;
                break;
            case GST_MESSAGE_STATE_CHANGED:
                // Có thể nhận nhiều lần STATE_CHANGED, coi như tín hiệu sống
                ok = true;
                break;
            default:
                break;
            }
            // Giải phóng tin nhắn → tránh rò rỉ bộ nhớ
            gst_message_unref(msg);
        }
        gst_object_unref(bus);
        return ok;
    }

    bool GStreamerCapture::open(const Options &opt)
    {
        release(); // nếu đang mở, đóng trước

        ensureGstInited(opt.gst_debug_level);

        opt_ = opt;
        pipeline_str_ = opt.pipeline.empty()
                            ? buildDefaultPipeline(/*src_hint*/ "", opt.width, opt.height, opt.fps)
                            : opt.pipeline;

        if (opt_.print_pipeline)
        {
            g_print("[GStreamerCapture] PIPELINE = %s\n", pipeline_str_.c_str());
        }

        if (!createPipelineFromString(pipeline_str_))
        {
            return false;
        }

        return start();
    }

    bool GStreamerCapture::start()
    {
        if (!pipeline_ || !appsink_)
            return false;

        // Yêu cầu chạy → pipeline bắt đầu lấy frame
        gst_element_set_state(pipeline_, GST_STATE_PLAYING);

        // Chờ một chút để bắt lỗi/đồng bộ (3s)
        // Đợi tối đa 3 giây để:
        // Bắt lỗi (camera ngắt, plugin lỗi)
        // Đợi STATE_CHANGED → PLAYING

        // Nếu lỗi hoặc timeout:
        // Dừng ngay (NULL)
        // playing_ = false
        // return false
        if (!waitInitialPrerollOrError(3 * GST_SECOND))
        {
            gst_element_set_state(pipeline_, GST_STATE_NULL);
            playing_ = false;
            return false;
        }
        playing_ = true;
        return true;
    }

    void GStreamerCapture::stop()
    {
        if (pipeline_)
        {
            gst_element_set_state(pipeline_, GST_STATE_NULL);
        }
        playing_ = false;
    }

    void GStreamerCapture::release()
    {
        if (pipeline_ || appsink_)
        {
            stop();
            if (appsink_)
            {
                gst_object_unref(appsink_);
                appsink_ = nullptr;
            }
            if (pipeline_)
            {
                gst_object_unref(pipeline_);
                pipeline_ = nullptr;
            }
        }
        playing_ = false;
    }

    // Đọc một frame từ appsink & clone ra CPU (cv::Mat out_bgr)
    bool GStreamerCapture::read(cv::Mat &out_bgr, int timeout_ms)
    {
        out_bgr.release();
        if (!isOpened())
            return false;

        const guint64 timeout_ns = (timeout_ms <= 0) ? 0 : (guint64)timeout_ms * 1000ull * 1000ull;

        // try_pull_sample: non-blocking nếu timeout=0; blocking nếu >0
        // GST_APP_SINK(appsink_): ép kiểu
        // try_pull_sample: lấy frame mới nhất
        // timeout_ns = 0 → không đợi
        // > 0 → đợi tối đa X ns
        // → sample chứa dữ liệu + metadata (caps)
        GstSample *sample = gst_app_sink_try_pull_sample(GST_APP_SINK(appsink_),
                                                         timeout_ns == 0 ? 0 : timeout_ns);
        if (!sample)
        {
            // Không có frame trong thời gian đợi (có thể camera chậm hoặc pipeline chưa ra hình)
            return false;
        }

        // buffer: dữ liệu ảnh thô (BGR)
        // caps: định dạng (width, height, format)
        GstBuffer *buffer = gst_sample_get_buffer(sample);
        GstCaps *caps = gst_sample_get_caps(sample);

        if (!buffer || !caps)
        {
            gst_sample_unref(sample);
            return false;
        }

        // Lấy kích thước khung hình từ caps
        // caps có dạng: video/x-raw, width=640, height=480, format=BGR
        // → Lấy W, H để tạo cv::Mat
        GstStructure *s = gst_caps_get_structure(caps, 0);
        int W = 0, H = 0;
        gst_structure_get_int(s, "width", &W);
        gst_structure_get_int(s, "height", &H);

        // Map vùng nhớ buffer để đọc
        GstMapInfo map;
        if (!gst_buffer_map(buffer, &map, GST_MAP_READ))
        {
            gst_sample_unref(sample);
            return false;
        }

        // Appsink đã được ép về video/x-raw,format=BGR ⇒ CV_8UC3
        // Ta tạo cv::Mat trỏ vào dữ liệu trong buffer, sau đó .clone() để sở hữu riêng (tránh nhấp nháy/đụng bộ nhớ)
        cv::Mat view(H, W, CV_8UC3, (void *)map.data); // ← chỉ "nhìn" vào buffer
        out_bgr = view.clone();                        // ← copy dữ liệu → sở hữu riêng

        // Giải phóng map/sample (buffer dữ liệu do GStreamer quản lý)
        gst_buffer_unmap(buffer, &map);
        gst_sample_unref(sample);
        return !out_bgr.empty();
    }
}