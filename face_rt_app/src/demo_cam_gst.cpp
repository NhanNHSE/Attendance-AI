// src/main.cpp
#include <gst/gst.h>
#include <string>
#include <cstdio>
#include <gst/app/gstappsink.h>
#include <opencv2/opencv.hpp>
#include "detectors/yolo_trt.hpp"
#include "detectors/common/letterbox.hpp"

// --- Helpers --------------------------------------------------------------
static bool has_element(const char *name)
{
    GstElementFactory *f = gst_element_factory_find(name);
    if (f)
    {
        gst_object_unref(f);
        return true;
    }
    return false;
}

// static const std::string RTSP_URL ="rtsp://user:pass@192.168.1.50:554/Streaming/Channels/101";

// static std::string build_pipeline() {
//     std::string src;
//     if (has_element("mfvideosrc"))    src = "mfvideosrc device-index=0";
//     else if (has_element("dshowsrc")) src = "dshowsrc";
//     else                              src = "autovideosrc";

//     return src + " ! "
//            "queue leaky=2 max-size-buffers=1 ! "
//            "decodebin ! "
//            "videoconvert n-threads=4 ! "
//            "video/x-raw,format=BGR ! "
//            "queue leaky=2 max-size-buffers=1 ! "
//            "appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false";
// }

static std::string build_pipeline()
{
    std::string src = "rtspsrc location=rtsp://admin:admin@192.168.1.66:554/unicaststream/1 "
                      "latency=0 protocols=tcp ! "
                      "rtph264depay ! h264parse ! ";

    return src +
           "queue leaky=2 max-size-buffers=1 ! "
           "decodebin ! "
           "videoconvert n-threads=4 ! "
           "video/x-raw,format=BGR ! "
           "queue leaky=2 max-size-buffers=1 ! "
           "appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false";
}

static void print_gst_error(GstMessage *msg)
{
    GError *err = nullptr;
    gchar *dbg = nullptr;
    gst_message_parse_error(msg, &err, &dbg);
    g_printerr("GST ERROR: %s\nDETAILS: %s\n",
               err ? err->message : "(null)", dbg ? dbg : "(null)");
    if (err)
        g_error_free(err);
    if (dbg)
        g_free(dbg);
}

// --- Main -----------------------------------------------------------------
int main(int argc, char **argv)
{
    gst_init(&argc, &argv);
    g_setenv("GST_DEBUG", "3", TRUE);

    std::string PIPELINE = build_pipeline();
    g_print("PIPELINE = %s\n", PIPELINE.c_str());

    GError *err = nullptr;
    GstElement *pipe = gst_parse_launch(PIPELINE.c_str(), &err);
    if (!pipe)
    {
        g_printerr("Pipeline error: %s\n", err ? err->message : "(null)");
        if (err)
            g_error_free(err);
        return -1;
    }

    GstElement *sink = gst_bin_get_by_name(GST_BIN(pipe), "sink");
    if (!sink)
    {
        g_printerr("No appsink found!\n");
        gst_object_unref(pipe);
        return -2;
    }

    // Bắt lỗi sớm
    GstBus *bus = gst_element_get_bus(pipe);
    gst_element_set_state(pipe, GST_STATE_PLAYING);

    if (GstMessage *msg = gst_bus_timed_pop_filtered(
            bus, 3 * GST_SECOND,
            (GstMessageType)(GST_MESSAGE_ERROR | GST_MESSAGE_STATE_CHANGED | GST_MESSAGE_EOS)))
    {
        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR)
        {
            print_gst_error(msg);
            gst_message_unref(msg);
            gst_object_unref(bus);
            gst_element_set_state(pipe, GST_STATE_NULL);
            gst_object_unref(sink);
            gst_object_unref(pipe);
            return -3;
        }
        gst_message_unref(msg);
    }
    gst_object_unref(bus);

    // TensorRT loader
    std::string engine_path = "C:/msys64/home/VanVD/face_rt_app/assets/models/yolov5l-face/yolov5l-face_640_640_fp16.plan";
    YoloTRT yolo(engine_path);

    auto inDims = yolo.yoloConfig(); // expect 1x3x640x640
    std::vector<float> inBuf(inDims.batch_size * inDims.num_channels * inDims.input_height * inDims.input_width);

    std::vector<float> outBuf;

    int frames = 0, no_sample_ticks = 0;
    double last = (double)cv::getTickCount();

    while (true)
    {
        GstSample *sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 100 * 1000);
        if (!sample)
        {
            if (++no_sample_ticks % 10 == 0)
            {
                g_printerr("No frame for ~1s. If webcam is MJPG, consider adding 'jpegdec' or 'decodebin'.\n");
            }
            continue;
        }
        no_sample_ticks = 0;

        GstBuffer *buffer = gst_sample_get_buffer(sample);
        GstCaps *caps = gst_sample_get_caps(sample);
        GstMapInfo map;
        gst_buffer_map(buffer, &map, GST_MAP_READ);

        GstStructure *s = gst_caps_get_structure(caps, 0);
        int W = 0, H = 0;
        gst_structure_get_int(s, "width", &W);
        gst_structure_get_int(s, "height", &H);

        // Clone để tránh nhấp nháy
        cv::Mat frame(H, W, CV_8UC3, (void *)map.data);
        cv::Mat img = frame.clone();

        // Giải phóng sau khi hiển thị
        gst_buffer_unmap(buffer, &map);
        gst_sample_unref(sample);

        // // Preprocess
        float scale;
        cv::Scalar pad;
        cv::Mat lb = letterbox(img, inDims.input_width, inDims.input_height, scale, pad);
        pack_nchw(lb, inBuf.data());

        if (!yolo.infer(inBuf.data(), outBuf))
        {
            fprintf(stderr, "infer failed\n");
            continue;
        }

        // Output shape heuristics
        int stride = 16; // assumed per row
        int num = (int)(outBuf.size() / stride);
        auto dets = decodeYoloFace(outBuf, num, /*is_xywh=*/true,
                                   /*conf_thres=*/0.3f, /*iou_thres=*/0.45f,
                                   img.size(), cv::Size(inDims.input_width, inDims.input_height), pad, scale);

        // Draw
        for (const auto &d : dets)
        {
            cv::rectangle(img, d.bbox, {0, 255, 0}, 2);
            char txt[64];
            sprintf(txt, "%.2f", d.confident);
            cv::putText(img, txt, d.bbox.tl() + cv::Point(0, -3), cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 255, 0}, 2);
            for (const auto &p : d.lms)
            {
                cv::circle(img, p, 2, {255, 0, 0}, -1);
            }
        }

        // FPS overlay
        frames++;
        double now = (double)cv::getTickCount();
        double dt = (now - last) / cv::getTickFrequency();
        double fps = frames / dt;
        frames = 0;
        last = now;
        char t[64];
        std::snprintf(t, sizeof(t), "FPS: %.1f", fps);
        cv::putText(img, t, {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {255, 255, 255}, 2);
        cv::imshow("YOLOv5-Face TRT", img);
        if (cv::waitKey(1) == 27)
            break;
    }

    // Cleanup
    gst_element_set_state(pipe, GST_STATE_NULL);
    gst_object_unref(sink);
    gst_object_unref(pipe);
    cv::destroyAllWindows();
    return 0;
}