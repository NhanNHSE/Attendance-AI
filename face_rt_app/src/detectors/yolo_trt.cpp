//  --- yolo_trt.cpp  ---
#include "detectors/yolo_trt.hpp"
#include <fstream>

namespace
{
    struct Logger : public nvinfer1::ILogger
    {
        void log(Severity s, const char *m) noexcept override
        {
            if (s <= Severity::kWARNING)
                fprintf(stderr, "[TRT] %s\n", m);
        }
    } gLogger;
}

YoloTRT::YoloTRT(const std::string &engine_path)
{
    if (!loadEngine(engine_path))
        throw std::runtime_error("Failed to load engine");

    allocateBuffer();
    cudaStreamCreate(&stream_);
}

YoloTRT::~YoloTRT()
{
    if (stream_)
        cudaStreamDestroy(stream_);

    // # dùng tạm thời
    // sử dụng smart pointers (như std::unique_ptr với custom deleter)
    ctx_ = nullptr;
    engine_ = nullptr;
    runtime_ = nullptr;
    if (d_in_)
        cudaFree(d_in_);
    if (d_out_)
        cudaFree(d_out_);
}

// Load .engine file
bool YoloTRT::loadEngine(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
    {
        std::cout << "[ERROR] Failed to open file: " << path << std::endl;
        return false;
    }

    f.seekg(0, std::ios::end);
    size_t sz = (size_t)f.tellg();
    f.seekg(0);

    std::vector<char> buf(sz);
    f.read(buf.data(), sz);
    std::cout << "[INFO] Read engine file, size: " << sz << " bytes" << std::endl;

    runtime_ = nvinfer1::createInferRuntime(gLogger);
    if (!runtime_)
    {
        std::cout << "[ERROR] Failed to create InferRuntime" << std::endl;
        return false;
    }

    engine_ = runtime_->deserializeCudaEngine(buf.data(), sz);
    if (!engine_)
    {
        std::cout << "[ERROR] Failed to deserialize engine" << std::endl;
        return false;
    }
    std::cout << "[INFO] Engine deserialized successfully" << std::endl;

    ctx_ = engine_->createExecutionContext();
    if (!ctx_)
    {
        std::cout << "[ERROR] Failed to create ExecutionContext" << std::endl;
        return false;
    }
    std::cout << "[INFO] ExecutionContext created successfully" << std::endl;

    in_idx_ = 0;
    out_idx_ = 1;

    // GET TENSOR NAMES
    const char *input_name = engine_->getIOTensorName(in_idx_);
    const char *output_name = engine_->getIOTensorName(out_idx_);
    std::cout << "[INFO] Input tensor name: " << (input_name ? input_name : "nullptr") << std::endl;
    std::cout << "[INFO] Output tensor name: " << (output_name ? output_name : "nullptr") << std::endl;

    auto inDims = engine_->getTensorShape(input_name);

    cfg_.batch_size = inDims.d[0] > 0 ? inDims.d[0] : 1;
    cfg_.num_channels = inDims.d[1];
    cfg_.input_height = inDims.d[2];
    cfg_.input_width = inDims.d[3];

    std::cout << "[INFO] Input shape: ["
              << cfg_.batch_size << ", " << cfg_.num_channels << ", " << cfg_.input_height << ", " << cfg_.input_width << "]" << std::endl;

    auto outDims = engine_->getTensorShape(output_name);
    int num = outDims.d[1];
    int ch = outDims.nbDims >= 3 ? outDims.d[2] : 16;
    std::cout << "[INFO] Output dims: nbDims=" << outDims.nbDims
              << ", d[0]=" << outDims.d[0]
              << ", d[1]=" << outDims.d[1];
    if (outDims.nbDims >= 3)
        std::cout << ", d[2]=" << outDims.d[2];
    std::cout << std::endl;
    std::cout << "[INFO] Output: num=" << num << ", ch=" << ch << std::endl;

    out_bytes_ = (size_t)cfg_.batch_size * num * ch * sizeof(float);
    std::cout << "[INFO] Output buffer size: " << out_bytes_ << " bytes" << std::endl;

    std::cout << "[SUCCESS] Engine loaded successfully!" << std::endl;
    return true;
}

// Cấp phát bộ nhớ GPU
void YoloTRT::allocateBuffer()
{
    in_bytes_ = (size_t)cfg_.batch_size * cfg_.num_channels * cfg_.input_height * cfg_.input_width * sizeof(float);
    // std::cout << "[INFO] Input buffer size: " << in_bytes_ << " bytes" << std::endl;
    // cudaMalloc: cấp phát bộ nhớ trực tiếp trên GPU
    cudaMalloc(&d_in_, in_bytes_);
    cudaMalloc(&d_out_, out_bytes_);
}

bool YoloTRT::infer(const float *in_host, std::vector<float> &out_host)
{
    // 1. Gán binding (input/output GPU)
    void *bindings[2] = {nullptr};
    bindings[in_idx_] = d_in_;
    bindings[out_idx_] = d_out_;

    // 2. Copy input: CPU → GPU (bất đồng bộ)
    cudaMemcpyAsync(d_in_, in_host, in_bytes_, cudaMemcpyHostToDevice, stream_);

    if (!ctx_->executeV2(bindings))
    {
        return false;
    }

    out_host.resize(out_bytes_ / sizeof(float));

    cudaMemcpyAsync(out_host.data(), d_out_, out_bytes_, cudaMemcpyDeviceToHost, stream_);

    // Wait for everything
    cudaStreamSynchronize(stream_);
    return true;
}

// // -------------- Postprocess -----------------
#include "detectors/common/nms.hpp"

static inline void xywh2xyxy(float &x1, float &y1, float &x2, float &y2)
{
    float cx = x1, cy = y1, w = x2, h = y2;
    x1 = cx - w * 0.5f;
    y1 = cy - h * 0.5f;
    x2 = cx + w * 0.5f;
    y2 = cy + h * 0.5f;
}

// std::vector<FaceOption> decodeYoloFace(
//     const std::vector<float> &pred,
//     int num, bool is_xywh, float conf_thres, float iou_thres,
//     const cv::Size &img_shape, const cv::Size &net_shape,
//     const cv::Scalar &pad, float scale)
// {
//     std::cout << "[DECODE] Start decoding " << num << " predictions (conf_thres="
//               << conf_thres << ", iou_thres=" << iou_thres << ")\n";
//     std::cout << "[DECODE] Image shape: " << img_shape << ", Net shape: " << net_shape
//               << ", Pad: (" << pad[0] << "," << pad[1] << "), Scale: " << scale << "\n";

//     const int stride = 16;
//     std::vector<cv::Rect> boxes;
//     boxes.reserve(num);
//     std::vector<float> scores;
//     scores.reserve(num);
//     std::vector<std::array<float, 10>> landmarks;
//     landmarks.reserve(num);

//     int valid_before_nms = 0;

//     for (int i = 0; i < num; ++i)
//     {
//         const float *p = pred.data() + i * stride;

//         // Raw values
//         float x1 = p[0], y1 = p[1], x2 = p[2], y2 = p[3];
//         float conf = p[4];

//         if (conf < conf_thres)
//         {
//             if (i < 5)
//             { // Log only first few low-conf cases
//                 std::cout << "[DECODE] Skip low conf [" << i << "]: conf=" << conf << " < " << conf_thres << "\n";
//             }
//             continue;
//         }

//         if (is_xywh)
//         {
//             xywh2xyxy(x1, y1, x2, y2);
//         }

//         // De-letterbox
//         float orig_x1 = (x1 - pad[0]) / scale;
//         float orig_y1 = (y1 - pad[1]) / scale;
//         float orig_x2 = (x2 - pad[0]) / scale;
//         float orig_y2 = (y2 - pad[1]) / scale;

//         // Clamp
//         orig_x1 = std::clamp(orig_x1, 0.f, (float)img_shape.width - 1);
//         orig_y1 = std::clamp(orig_y1, 0.f, (float)img_shape.height - 1);
//         orig_x2 = std::clamp(orig_x2, 0.f, (float)img_shape.width - 1);
//         orig_y2 = std::clamp(orig_y2, 0.f, (float)img_shape.height - 1);

//         int w = (int)std::max(0.f, orig_x2 - orig_x1);
//         int h = (int)std::max(0.f, orig_y2 - orig_y1);
//         if (w <= 0 || h <= 0)
//         {
//             std::cout << "[DECODE] Skip invalid box [" << i << "]: w=" << w << ", h=" << h << "\n";
//             continue;
//         }

//         // Save box & score
//         boxes.emplace_back((int)orig_x1, (int)orig_y1, w, h);
//         scores.emplace_back(conf);
//         ++valid_before_nms;

//         // Landmarks (5 points: 10 values)
//         std::array<float, 10> l{};
//         bool lm_valid = true;
//         for (int k = 0; k < 5; ++k)
//         {
//             float lx = p[5 + 2 * k];
//             float ly = p[5 + 2 * k + 1];
//             lx = (lx - pad[0]) / scale;
//             ly = (ly - pad[1]) / scale;

//             // Optional: clamp landmarks too
//             lx = std::clamp(lx, 0.f, (float)img_shape.width);
//             ly = std::clamp(ly, 0.f, (float)img_shape.height);

//             l[2 * k] = lx;
//             l[2 * k + 1] = ly;

//             if (lx < 0 || ly < 0 || lx > img_shape.width || ly > img_shape.height)
//                 lm_valid = false;
//         }
//         landmarks.emplace_back(l);

//         // Log first few valid detections
//         if (valid_before_nms <= 3)
//         {
//             std::cout << "[DECODE] Valid [" << i << "]: box=(" << orig_x1 << "," << orig_y1
//                       << "," << orig_x2 << "," << orig_y2 << "), conf=" << conf
//                       << ", size=" << w << "x" << h << "\n";
//             std::cout << "   Landmarks: ";
//             for (int k = 0; k < 5; ++k)
//                 std::cout << "(" << l[2 * k] << "," << l[2 * k + 1] << ") ";
//             std::cout << "\n";
//         }
//     }

//     std::cout << "[DECODE] After filtering: " << valid_before_nms
//               << " valid detections (before NMS)\n";

//     // NMS
//     std::vector<int> keep;
//     nms_cpu(boxes, scores, iou_thres, keep);
//     std::cout << "[NMS] Kept " << keep.size() << " boxes after NMS\n";

//     // Final output
//     std::vector<FaceOption> out;
//     out.reserve(keep.size());
//     for (size_t j = 0; j < keep.size(); ++j)
//     {
//         int idx = keep[j];
//         FaceOption d;
//         d.bbox = boxes[idx];
//         d.confident = scores[idx];

//         for (int k = 0; k < 5; ++k)
//         {
//             float lx = landmarks[idx][2 * k];
//             float ly = landmarks[idx][2 * k + 1];
//             d.lms.emplace_back(lx, ly);
//         }

//         // Log final results
//         if (j < 3)
//         {
//             std::cout << "[RESULT] #" << j << ": conf=" << d.confident
//                       << ", box=" << d.bbox << "\n";
//             std::cout << "   5 Landmarks: ";
//             for (const auto &pt : d.lms)
//                 std::cout << "(" << pt.x << "," << pt.y << ") ";
//             std::cout << "\n";
//         }

//         out.emplace_back(std::move(d));
//     }

//     // std::cout << "[DECODE] Done! Final detections: " << out.size() << "\n\n";
//     return out;
// }

std::vector<FaceOption> decodeYoloFace(
    const std::vector<float> &pred,
    int num, bool is_xywh, float conf_thres, float iou_thres,
    const cv::Size &img_shape, const cv::Size &net_shape,
    const cv::Scalar &pad, float scale)
{
    // pred layout: num x 16 (assumed)
    const int stride = 16;
    std::vector<cv::Rect> boxes;
    boxes.reserve(num);
    std::vector<float> scores;
    scores.reserve(num);
    std::vector<std::array<float, 10>> landmarks;
    landmarks.reserve(num);

    for (int i = 0; i < num; i++)
    {
        const float *p = pred.data() + i * stride;
        float x1 = p[0], y1 = p[1], x2 = p[2], y2 = p[3];
        float s = p[4];
        if (s < conf_thres)
            continue;
        if (is_xywh)
            xywh2xyxy(x1, y1, x2, y2);

        // De-letterbox back to original image
        x1 = (x1 - (float)pad[0]) / scale;
        y1 = (y1 - (float)pad[1]) / scale;
        x2 = (x2 - (float)pad[0]) / scale;
        y2 = (y2 - (float)pad[1]) / scale;
        x1 = std::clamp(x1, 0.f, (float)img_shape.width - 1);
        y1 = std::clamp(y1, 0.f, (float)img_shape.height - 1);
        x2 = std::clamp(x2, 0.f, (float)img_shape.width - 1);
        y2 = std::clamp(y2, 0.f, (float)img_shape.height - 1);

        int w = (int)std::max(0.f, x2 - x1);
        int h = (int)std::max(0.f, y2 - y1);
        if (w <= 0 || h <= 0)
            continue;

        boxes.emplace_back((int)x1, (int)y1, w, h);
        scores.emplace_back(s);

        std::array<float, 10> l{};
        for (int k = 0; k < 5; k++)
        {
            float lx = p[5 + 2 * k];
            float ly = p[5 + 2 * k + 1];
            lx = (lx - (float)pad[0]) / scale;
            ly = (ly - (float)pad[1]) / scale;
            l[2 * k] = lx;
            l[2 * k + 1] = ly;
        }
        landmarks.emplace_back(l);
    }

    // NMS
    std::vector<int> keep;
    nms_cpu(boxes, scores, iou_thres, keep);

    std::vector<FaceOption> out;
    out.reserve(keep.size());
    for (int idx : keep)
    {
        FaceOption d;
        d.bbox = boxes[idx];
        d.confident = scores[idx];
        for (int k = 0; k < 5; k++)
        {
            d.lms.emplace_back(landmarks[idx][2 * k], landmarks[idx][2 * k + 1]);
        }
        out.emplace_back(std::move(d));
    }
    return out;
}
