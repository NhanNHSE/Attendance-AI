#pragma once
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

// struct EmbedDims {
//     int n{1}, c{3}, h{112}, w{112};
//     int out_dim{512};
// };

struct EmbedConfig
{
    int batch_size{1};
    int num_channels{3};
    int input_width{112};
    int input_height{112};

    int output_dim{512};
};

class MobileFaceNetTRT
{
public:
    explicit MobileFaceNetTRT(const std::string &engine_path);
    ~MobileFaceNetTRT();

    // (Re)load TensorRT engine from .plan / .engine
    bool loadEngine(const std::string &engine_path);

    // Allocate device buffers based on engine I/O dims
    void allocateBuffer();

    // Accessors
    const EmbedConfig &embedConfig() const { return cfg_; }
    int embeddingDim() const { return cfg_.output_dim; }

    // Face alignment using 5-point landmarks to 112x112 (MobileFaceNet standard)
    // "lms" must contain exactly 5 points: [left_eye, right_eye, nose, left_mouth, right_mouth]
    static cv::Mat face_alignment(
        const cv::Mat &img,
        const std::vector<cv::Point2f> &lms,
        const cv::Size &out_size = cv::Size(112, 112));

    // Run raw inference (expects already preprocessed NCHW float[1x3xHxW])
    bool infer(const float *in_host, std::vector<float> &out_host);

    // High-level: preprocess aligned crop -> infer -> L2-normalize
    bool embed(const cv::Mat &aligned112, std::vector<float> &embedding);

    // Utility
    static void l2_normalize(std::vector<float> &v, float eps = 1e-9f);

private:
    nvinfer1::IRuntime *runtime_{nullptr};
    nvinfer1::ICudaEngine *engine_{nullptr};
    nvinfer1::IExecutionContext *ctx_{nullptr};
    cudaStream_t stream_{};

    void *d_in_{nullptr};
    void *d_out_{nullptr};

    size_t in_bytes_{0};
    size_t out_bytes_{0};

    int in_idx_{0};
    int out_idx_{1};

    EmbedConfig cfg_{}; // contains NCHW and out_dim
};
