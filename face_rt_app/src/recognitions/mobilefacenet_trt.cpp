#include "recognitions/mobilefacenet_trt.hpp"
#include <fstream>
#include <iostream>
#include <memory>

namespace
{
    struct Logger : public nvinfer1::ILogger
    {
        void log(Severity s, const char *m) noexcept override
        {
            if (s <= Severity::kWARNING)
                std::fprintf(stderr, "[TRT] %s\n", m);
        }
    } gLogger;

    static inline void pack_nchw_rgb01(const cv::Mat &img, float *dst)
    {
        CV_Assert(img.channels() == 3);
        const int H = img.rows, W = img.cols;
        size_t plane = (size_t)H * W;
        float *pR = dst + 0 * plane;
        float *pG = dst + 1 * plane;
        float *pB = dst + 2 * plane;
        for (int y = 0; y < H; ++y)
        {
            const uchar *row = img.ptr<uchar>(y);
            for (int x = 0; x < W; ++x)
            {
                float b = row[x * 3 + 0] / 255.0f;
                float g = row[x * 3 + 1] / 255.0f;
                float r = row[x * 3 + 2] / 255.0f;
                pR[y * W + x] = r;
                pG[y * W + x] = g;
                pB[y * W + x] = b;
            }
        }
    }

    // Five-point template for 112x112 (InsightFace/MobileFaceNet)
    static inline std::vector<cv::Point2f> template_5pts_112()
    {
        return {
            {38.2946f, 51.6963f},
            {73.5318f, 51.5014f},
            {56.0252f, 71.7366f},
            {41.5493f, 92.3655f},
            {70.7299f, 92.2041f}};
    }
}

MobileFaceNetTRT::MobileFaceNetTRT(const std::string &engine_path)
{
    if (!loadEngine(engine_path))
        throw std::runtime_error("MobileFaceNetTRT: cannot load engine");
    allocateBuffer();
    cudaStreamCreate(&stream_);
}

MobileFaceNetTRT::~MobileFaceNetTRT()
{
    if (stream_)
        cudaStreamDestroy(stream_);
    if (d_in_)
        cudaFree(d_in_);
    if (d_out_)
        cudaFree(d_out_);
    ctx_ = nullptr;
    engine_ = nullptr;
    runtime_ = nullptr; // managed by TRT runtime
}

bool MobileFaceNetTRT::loadEngine(const std::string &engine_path)
{
    std::ifstream f(engine_path, std::ios::binary);
    if (!f)
    {
        std::cout << "[ERROR] Failed to open file: " << engine_path << std::endl;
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

    // Assume single input/output network
    in_idx_ = 0;
    out_idx_ = 1;
    const char *input_name = engine_->getIOTensorName(in_idx_);
    const char *output_name = engine_->getIOTensorName(out_idx_);
    std::cout << "[INFO] Input tensor name: " << (input_name ? input_name : "nullptr") << std::endl;
    std::cout << "[INFO] Output tensor name: " << (output_name ? output_name : "nullptr") << std::endl;

    auto inDims = engine_->getTensorShape(input_name);
    auto outDims = engine_->getTensorShape(output_name);

    cfg_.batch_size = inDims.d[0] > 0 ? inDims.d[0] : 1;
    cfg_.num_channels = inDims.d[1];
    cfg_.input_height = inDims.d[2];
    cfg_.input_width = inDims.d[3];

    // Expect output [N, D] or [N, D, 1, 1]
    if (outDims.nbDims == 2)
    {
        cfg_.output_dim = outDims.d[1];
    }
    else if (outDims.nbDims >= 2)
    {
        // flatten dims except batch
        int d = 1;
        for (int i = 1; i < outDims.nbDims; ++i)
            d *= outDims.d[i];
        cfg_.output_dim = d;
    }

    // in_bytes_ = (size_t)in_.n * in_.c * in_.h * in_.w * sizeof(float);
    // out_bytes_ = (size_t)in_.n * in_.out_dim * sizeof(float);
    in_bytes_ = (size_t)cfg_.batch_size * cfg_.num_channels * cfg_.input_height * cfg_.input_width * sizeof(float);
    out_bytes_ = (size_t)cfg_.batch_size * cfg_.output_dim * sizeof(float);

    std::cout << "MobileFaceNetTRT loaded. Input: " << cfg_.batch_size << "x" << cfg_.num_channels << "x" << cfg_.input_height << "x" << cfg_.input_width
              << ", Embedding dim: " << cfg_.output_dim << std::endl;
    return true;
}

void MobileFaceNetTRT::allocateBuffer()
{
    if (d_in_)
        cudaFree(d_in_);
    if (d_out_)
        cudaFree(d_out_);
    cudaMalloc(&d_in_, in_bytes_);
    cudaMalloc(&d_out_, out_bytes_);
}

bool MobileFaceNetTRT::infer(const float *in_host, std::vector<float> &out_host)
{
    void *bindings[2]{};
    bindings[in_idx_] = d_in_;
    bindings[out_idx_] = d_out_;
    cudaMemcpyAsync(d_in_, in_host, in_bytes_, cudaMemcpyHostToDevice, stream_);
    if (!ctx_->executeV2(bindings))
        return false;
    out_host.resize(out_bytes_ / sizeof(float));
    cudaMemcpyAsync(out_host.data(), d_out_, out_bytes_, cudaMemcpyDeviceToHost, stream_);
    cudaStreamSynchronize(stream_);
    return true;
}

bool MobileFaceNetTRT::embed(const cv::Mat &aligned112, std::vector<float> &embedding)
{
    CV_Assert(aligned112.cols == cfg_.input_width && aligned112.rows == cfg_.input_height && aligned112.channels() == 3);
    std::vector<float> input((size_t)cfg_.batch_size * cfg_.num_channels * cfg_.input_height * cfg_.input_width);
    pack_nchw_rgb01(aligned112, input.data());
    if (!infer(input.data(), embedding))
        return false;
    l2_normalize(embedding);
    return true;
}

void MobileFaceNetTRT::l2_normalize(std::vector<float> &v, float eps)
{
    double s = 0.0;
    for (float x : v)
        s += (double)x * x;
    float n = (float)std::sqrt(s + eps);
    if (n > 0)
        for (float &x : v)
            x /= n;
}

cv::Mat MobileFaceNetTRT::face_alignment(
    const cv::Mat &img,
    const std::vector<cv::Point2f> &lms,
    const cv::Size &out_size)
{
    CV_Assert(lms.size() == 5);
    auto dst = template_5pts_112();
    if (out_size != cv::Size(112, 112))
    {
        // scale template to arbitrary out_size
        float sx = out_size.width / 112.0f;
        float sy = out_size.height / 112.0f;
        for (auto &p : dst)
        {
            p.x *= sx;
            p.y *= sy;
        }
    }
    cv::Mat M = cv::estimateAffinePartial2D(lms, dst);
    cv::Mat aligned;
    cv::warpAffine(img, aligned, M, out_size, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return aligned;
}
