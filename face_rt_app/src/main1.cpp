// src/main.cpp
#include <string>
#include <cstdio>
#include <gst/app/gstappsink.h>
#include <opencv2/opencv.hpp>
#include "detectors/yolo_trt.hpp"
#include "detectors/common/letterbox.hpp"
#include "capture/capture_gst.hpp"
#include <filesystem>
#include <fstream>
#include "recognitions/mobilefacenet_trt.hpp"
namespace fs = std::filesystem;

static cv::Mat align_from_detection(const cv::Mat &img, const FaceOption &det)
{
    if (det.lms.size() == 5)
    {
        return MobileFaceNetTRT::face_alignment(img, det.lms, {112, 112});
    }
    cv::Rect r = det.bbox & cv::Rect(0, 0, img.cols, img.rows);
    cv::Mat crop = img(r).clone();
    cv::resize(crop, crop, {112, 112});
    return crop;
}

struct BankEntry
{
    std::string name;
    std::vector<float> emb;
};

static bool load_facebank_json(const fs::path &path, std::vector<BankEntry> &out)
{
    std::ifstream ifs(path);
    if (!ifs)
        return false;
    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    // Remove whitespace to simplify parsing
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c)
                           { return std::isspace(c); }),
            s.end());
    if (s.size() < 2 || s.front() != '[' || s.back() != ']')
        return false;

    size_t pos = 1; // after '['
    while (pos < s.size())
    {
        if (s[pos] == ']')
            break;
        if (s[pos] != '{')
        {
            ++pos;
            continue;
        }
        size_t obj_end = s.find('}', pos);
        if (obj_end == std::string::npos)
            break;
        std::string obj = s.substr(pos + 1, obj_end - pos - 1);

        BankEntry be;
        be.name.clear();
        be.emb.clear();
        // parse name
        size_t kname = obj.find("\"name\":\"");
        if (kname != std::string::npos)
        {
            size_t vbeg = kname + std::string("\"name\":\"").size();
            size_t vend = obj.find('"', vbeg);
            if (vend != std::string::npos)
                be.name = obj.substr(vbeg, vend - vbeg);
        }
        // parse embedding
        size_t kemb = obj.find("\"embedding\":[");
        if (kemb != std::string::npos)
        {
            size_t vbeg = kemb + std::string("\"embedding\":[").size();
            size_t vend = obj.find(']', vbeg);
            if (vend != std::string::npos)
            {
                std::string arr = obj.substr(vbeg, vend - vbeg);
                std::stringstream ss(arr);
                std::string num;
                while (std::getline(ss, num, ','))
                {
                    if (num.empty())
                        continue;
                    be.emb.push_back(static_cast<float>(std::atof(num.c_str())));
                }
            }
        }
        if (!be.name.empty() && !be.emb.empty())
            out.emplace_back(std::move(be));
        pos = obj_end + 1;
    }
    return !out.empty();
}

static float cosine_sim(const std::vector<float> &a, const std::vector<float> &b)
{
    if (a.size() != b.size() || a.empty())
        return -1.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0 ? static_cast<float>(dot / denom) : -1.0f;
}

int main()
{

    std::string facebank_json = "C:/msys64/home/VanVD/face_rt_app/assets/db/facebank.json";
    std::string detect_path_engine = "C:/msys64/home/VanVD/face_rt_app/assets/models/yolov5s-face/yolov5s-face_640_640_fp16.plan";
    std::string recogine_path_engine = "C:/msys64/home/VanVD/face_rt_app/assets/models/face_mobile_net/face_mobile_net_fp16.plan";
    float thr = 0.35f;
    if (!fs::exists(detect_path_engine) || !fs::exists(recogine_path_engine) || !fs::exists(facebank_json))
    {
        std::fprintf(stderr, "Model or facebank path invalid.\n");
        return 2;
    }

    YoloTRT yolo(detect_path_engine);
    MobileFaceNetTRT embedder(recogine_path_engine);

    std::vector<BankEntry> bank;
    if (!load_facebank_json(facebank_json, bank))
    {
        std::fprintf(stderr, "Failed to load facebank json: %s\n", facebank_json.c_str());
        return 3;
    }
    std::printf("Loaded %zu identities from %s\n", bank.size(), facebank_json.c_str());

    auto inDims = yolo.yoloConfig(); // expect 1x3x640x640
    std::vector<float> inBuf(inDims.batch_size * inDims.num_channels * inDims.input_height * inDims.input_width);

    std::vector<float> outBuf;

    int frames = 0, no_sample_ticks = 0;
    double last = (double)cv::getTickCount();
    cap::GStreamerCapture::Options opt;
    // opt.pipeline = cap::GStreamerCapture::buildDefaultPipeline("rtsp://user:pass@ip:554/...", 1280, 720, 30);
    opt.width = 1280;
    opt.height = 720;
    opt.fps = 30;
    opt.gst_debug_level = 3;

    cap::GStreamerCapture cap_gst;
    if (!cap_gst.open(opt))
    {
        std::cerr << "Open camera failed!\n";
        return 1;
    }

    cv::namedWindow("Camera", cv::WINDOW_NORMAL);
    while (true)
    {
        cv::Mat frame;
        if (cap_gst.read(frame, 100))
        {
            // cv::putText(frame, "GStreamer appsink (BGR)",
            //             {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {0, 255, 0}, 2);
            // cv::imshow("Camera", frame);
            cv::Mat img = frame.clone();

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

                cv::Mat aligned = align_from_detection(img, d);
                std::vector<float> emb;
                if (!embedder.embed(aligned, emb))
                    continue;

                // Find best match
                std::string best_name = "Unknown";
                float best_cos = -1.0f;
                for (const auto &it : bank)
                {
                    float c = cosine_sim(emb, it.emb);
                    if (c > best_cos)
                    {
                        best_cos = c;
                        best_name = it.name;
                    }
                }

                // Draw bbox + info
                cv::Scalar color = best_cos >= 0.4 ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
                cv::rectangle(img, d.bbox, color, 2);
                for (const auto &p : d.lms)
                {
                    cv::circle(img, p, 2, {255, 0, 0}, -1);
                }

                char label[256];
                std::snprintf(label, sizeof(label), "%s (%.2f)",
                              (best_cos >= thr ? best_name.c_str() : "Unknown"), best_cos);
                int base = 0;
                cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &base);
                cv::rectangle(img, d.bbox.tl() + cv::Point(0, -ts.height - 8), d.bbox.tl() + cv::Point(ts.width + 6, 0), color, -1);
                cv::putText(img, label, d.bbox.tl() + cv::Point(2, -4), cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 0}, 2);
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
        }
        if (cv::waitKey(1) == 27)
            break;
    }
    cv::destroyAllWindows();
}
