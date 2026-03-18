// main.cpp — RTSP/Webcam -> detect -> align -> embed -> cosine match -> draw
// Reference pipeline structure adapted from demo_cam_gst.cpp provided by user
#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <cctype>
#include <algorithm>
#include <numeric>
#include <cstdio>

#include "detectors/yolo_trt.hpp"
#include "detectors/common/letterbox.hpp"
#include "recognitions/mobilefacenet_trt.hpp"  // Your header for MobileFaceNetTRT

namespace fs = std::filesystem;

// ===================== Helpers: GStreamer =====================
static bool has_element(const char* name) {
    GstElementFactory* f = gst_element_factory_find(name);
    if (f) { gst_object_unref(f); return true; }
    return false;
}

static std::string build_pipeline_default() {
    std::string src;
    if (has_element("mfvideosrc"))      src = "mfvideosrc device-index=0"; // Windows Media Foundation
    else if (has_element("ksvideosrc")) src = "ksvideosrc";                // Windows (KSCAMERA)
    else if (has_element("v4l2src"))    src = "v4l2src device=/dev/video0";// Linux
    else if (has_element("dshowsrc"))   src = "dshowsrc";                  // Legacy Windows
    else                                 src = "autovideosrc";              // Fallback

    return src + " ! "
           "queue leaky=2 max-size-buffers=1 ! "
           "videoconvert n-threads=4 ! "
           "video/x-raw,format=BGR ! "
           "queue leaky=2 max-size-buffers=1 ! "
           "appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false";
}



// static std::string build_pipeline_default() {
//     std::string src = "rtspsrc location=rtsp://admin:admin@192.168.1.66:554/unicaststream/1 "
//                       "latency=0 protocols=tcp ! "
//                       "rtph264depay ! h264parse ! ";
    
//     return src +
//            "queue leaky=2 max-size-buffers=1 ! "
//            "decodebin ! "
//            "videoconvert n-threads=4 ! "
//            "video/x-raw,format=BGR ! "
//            "queue leaky=2 max-size-buffers=1 ! "
//            "appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false";
// }

static void print_gst_error(GstMessage* msg) {
    GError* err = nullptr; gchar* dbg = nullptr;
    gst_message_parse_error(msg, &err, &dbg);
    g_printerr("GST ERROR: %s\nDETAILS: %s\n",
               err ? err->message : "(null)", dbg ? dbg : "(null)");
    if (err) g_error_free(err);
    if (dbg) g_free(dbg);
}

// ===================== Helpers: Math & JSON =====================
static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return -1.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i=0;i<a.size();++i){ dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
    double denom = std::sqrt(na)*std::sqrt(nb);
    return denom>0 ? static_cast<float>(dot/denom) : -1.0f;
}

struct BankEntry {
    std::string name;
    std::vector<float> emb;
};

// Minimal JSON reader for the specific facebank format:
// [ {"name":"person1", "embedding":[0.1, -0.2, ...]}, ... ]
static bool load_facebank_json(const fs::path& path, std::vector<BankEntry>& out) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    // Remove whitespace to simplify parsing
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c){ return std::isspace(c); }), s.end());
    if (s.size()<2 || s.front()!='[' || s.back()!=']') return false;

    size_t pos = 1; // after '['
    while (pos < s.size()){
        if (s[pos] == ']') break;
        if (s[pos] != '{') { ++pos; continue; }
        size_t obj_end = s.find('}', pos);
        if (obj_end == std::string::npos) break;
        std::string obj = s.substr(pos+1, obj_end-pos-1);

        BankEntry be; be.name.clear(); be.emb.clear();
        // parse name
        size_t kname = obj.find("\"name\":\"");
        if (kname != std::string::npos){
            size_t vbeg = kname + std::string("\"name\":\"").size();
            size_t vend = obj.find('"', vbeg);
            if (vend != std::string::npos) be.name = obj.substr(vbeg, vend-vbeg);
        }
        // parse embedding
        size_t kemb = obj.find("\"embedding\":[");
        if (kemb != std::string::npos){
            size_t vbeg = kemb + std::string("\"embedding\":[").size();
            size_t vend = obj.find(']', vbeg);
            if (vend != std::string::npos){
                std::string arr = obj.substr(vbeg, vend-vbeg);
                std::stringstream ss(arr);
                std::string num;
                while (std::getline(ss, num, ',')){
                    if (num.empty()) continue;
                    be.emb.push_back(static_cast<float>(std::atof(num.c_str())));
                }
            }
        }
        if (!be.name.empty() && !be.emb.empty()) out.emplace_back(std::move(be));
        pos = obj_end + 1;
    }
    return !out.empty();
}

static cv::Mat align_from_detection(const cv::Mat& img, const FaceDet& det){
    if (det.lms.size() == 5){
        return MobileFaceNetTRT::face_alignment(img, det.lms, {112,112});
    }
    cv::Rect r = det.bbox & cv::Rect(0,0,img.cols,img.rows);
    cv::Mat crop = img(r).clone();
    cv::resize(crop, crop, {112,112});
    return crop;
}

// ===================== MAIN =====================
int main(int argc, char** argv){
    // CLI:
    // main [pipeline(optional)] <yolo.plan> <mobilefacenet.plan> <facebank.json> [threshold]

    std::string pipeline = build_pipeline_default();
    std::string facebank_json = "C:/msys64/home/VanVD/face_rt_app/assets/db/facebank.json";
    std::string yolo_plan  = "C:/msys64/home/VanVD/face_rt_app/assets/models/yolov5l-face/yolov5l-face_640_640_fp16.plan";
    std::string mf_plan    = "C:/msys64/home/VanVD/face_rt_app/assets/models/face_mobile_net/face_mobile_net_fp16.plan";
    float thr = 0.35f;
    float det_conf = 0.5f;

    if (!fs::exists(yolo_plan) || !fs::exists(mf_plan) || !fs::exists(facebank_json)){
        std::fprintf(stderr, "Model or facebank path invalid.\n");
        return 2;
    }

    // Load facebank
    std::vector<BankEntry> bank;
    if (!load_facebank_json(facebank_json, bank)){
        std::fprintf(stderr, "Failed to load facebank json: %s\n", facebank_json.c_str());
        return 3;
    }
    std::printf("Loaded %zu identities from %s\n", bank.size(), facebank_json.c_str());

    // Init GStreamer
    gst_init(&argc, &argv);
    g_setenv("GST_DEBUG", "2", TRUE);

    std::string PIPELINE = pipeline.empty() ? build_pipeline_default() : pipeline;
    g_print("PIPELINE = %s\n", PIPELINE.c_str());

    GError* gerr = nullptr;
    GstElement* pipe = gst_parse_launch(PIPELINE.c_str(), &gerr);
    if (!pipe){
        g_printerr("Pipeline error: %s\n", gerr ? gerr->message : "(null)");
        if (gerr) g_error_free(gerr);
        return -10;
    }
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipe), "sink");
    if (!sink){
        g_printerr("No appsink found!\n");
        gst_object_unref(pipe);
        return -11;
    }

    // Start state & early error check
    GstBus* bus = gst_element_get_bus(pipe);
    gst_element_set_state(pipe, GST_STATE_PLAYING);
    if (GstMessage* msg = gst_bus_timed_pop_filtered(bus, 3*GST_SECOND,
            (GstMessageType)(GST_MESSAGE_ERROR | GST_MESSAGE_STATE_CHANGED | GST_MESSAGE_EOS))){
        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR){
            print_gst_error(msg);
            gst_message_unref(msg);
            gst_object_unref(bus);
            gst_element_set_state(pipe, GST_STATE_NULL);
            gst_object_unref(sink);
            gst_object_unref(pipe);
            return -12;
        }
        gst_message_unref(msg);
    }
    gst_object_unref(bus);

    // Init TensorRT models
    YoloTRT yolo(yolo_plan);
    auto inDims = yolo.inputDims(); // expect 1x3xWxH
    std::vector<float> inDet(inDims.c*inDims.h*inDims.w);
    std::vector<float> outDet;

    MobileFaceNetTRT embedder(mf_plan);

    int frames=0; double last=(double)cv::getTickCount();

    while (true){
        GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 100*1000);
        if (!sample) continue;
        GstBuffer* buffer = gst_sample_get_buffer(sample);
        GstCaps* caps = gst_sample_get_caps(sample);
        GstMapInfo map; gst_buffer_map(buffer, &map, GST_MAP_READ);
        GstStructure* st = gst_caps_get_structure(caps, 0);
        int W=0,H=0; gst_structure_get_int(st, "width", &W); gst_structure_get_int(st, "height", &H);

        cv::Mat frame(H, W, CV_8UC3, (void*)map.data);
        cv::Mat img = frame.clone();
        gst_buffer_unmap(buffer, &map);
        gst_sample_unref(sample);

        // Detect
        float scale; cv::Scalar pad;
        cv::Mat lb = letterbox(img, inDims.w, inDims.h, scale, pad);
        pack_nchw(lb, inDet.data());
        if (!yolo.infer(inDet.data(), outDet)) { std::fprintf(stderr,"yolo infer failed\n"); continue; }

        // Heuristic: each row = 16 floats (xywh + score + 10 lms)
        int stride = 16;
        int num = (int)(outDet.size()/stride);
        auto dets = decodeYoloFace(outDet, num, /*is_xywh=*/true,
                                   /*conf_thres=*/det_conf, /*iou_thres=*/0.45f,
                                   img.size(), cv::Size(inDims.w,inDims.h), pad, scale);

        // For each face: align -> embed -> cosine match -> draw
        for (auto& d : dets){
            cv::Mat aligned = align_from_detection(img, d);

            std::vector<float> emb; 
            if (!embedder.embed(aligned, emb)) continue;

            // Find best match
            std::string best_name = "Unknown";
            float best_cos = -1.0f;
            for (const auto& it : bank){
                float c = cosine_sim(emb, it.emb);
                if (c > best_cos){ best_cos = c; best_name = it.name; }
            }

            // Draw bbox + info
            cv::Scalar color = best_cos >= thr ? cv::Scalar(0,255,0) : cv::Scalar(0,0,255);
            cv::rectangle(img, d.bbox, color, 2);
            for (const auto& p : d.lms){ cv::circle(img, p, 2, {255,0,0}, -1); }

            char label[256];
            std::snprintf(label, sizeof(label), "%s (%.2f)",
                          (best_cos>=thr? best_name.c_str() : "Unknown"), best_cos);
            int base=0; cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &base);
            cv::rectangle(img, d.bbox.tl()+cv::Point(0,-ts.height-8), d.bbox.tl()+cv::Point(ts.width+6,0), color, -1);
            cv::putText(img, label, d.bbox.tl()+cv::Point(2,-4), cv::FONT_HERSHEY_SIMPLEX, 0.6, {0,0,0}, 2);
        }

        // FPS overlay
        frames++;
        double now=(double)cv::getTickCount();
        double dt=(now-last)/cv::getTickFrequency();
        double fps = frames/dt; frames=0; last=now;
        char t[64]; std::snprintf(t, sizeof(t), "FPS: %.1f", fps);
        cv::putText(img, t, {10,30}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {255,255,255}, 2);

        cv::imshow("Face RT (TRT)", img);
        int key = cv::waitKey(1);
        if (key==27 || key=='q' || key=='Q') break;
    }

    gst_element_set_state(pipe, GST_STATE_NULL);
    gst_object_unref(sink);
    gst_object_unref(pipe);
    cv::destroyAllWindows();
    return 0;
}
