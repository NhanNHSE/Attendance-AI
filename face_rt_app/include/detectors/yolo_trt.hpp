#pragma once
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <memory>

struct FaceOption
{
    cv::Rect bbox;
    float confident;
    std::vector<cv::Point2f> lms;
};

struct YoloConfig
{
    int batch_size{1};
    int num_channels{3};
    int input_width{640};
    int input_height{640};

    float conf_threshold{0.5f};
    float nms_threshold{0.5f};
};

class YoloTRT
{
public:
    explicit YoloTRT(
        const std::string &engine_path);
    ~YoloTRT();
    const YoloConfig &yoloConfig() const { return cfg_; }
    bool preprocess(const cv::Mat &frame);
    // bool infer();
    // const std::vector<float>& getOutput() const { return out_host_; }
    bool infer(const float *in_host, std::vector<float> &out_host);
    // std::vector<FaceOption> postprocess(
    //     float conf_threshold = 0.5f,
    //     float nms_threshold = 0.5f,
    //     float scale_w = 1.0f,
    //     float scare_h = 1.0f);

    // double last_infer_time_ms() const override { return last_infer_ms_; }

private:
    nvinfer1::IRuntime *runtime_{nullptr};
    nvinfer1::ICudaEngine *engine_{nullptr};
    nvinfer1::IExecutionContext *ctx_{nullptr};
    cudaStream_t stream_{};

    void *d_in_{nullptr};  // Bộ nhớ GPU cho input
    void *d_out_{nullptr}; // Bộ nhớ GPU cho output
    std::vector<float> out_host_;

    size_t in_bytes_{0}, out_bytes_{0};
    int in_idx_{0}, out_idx_{1};

    YoloConfig cfg_{};

    bool loadEngine(const std::string &path);
    void allocateBuffer();
};

std::vector<FaceOption> decodeYoloFace(
    const std::vector<float> &pred, // mảng phẳng chứa output
    int num,                        // số lượng detection (số hàng)
    bool is_xywh,                   // true: output là cx,cy,w,h | false: x1,y1,x2,y2
    float conf_thres,               // ngưỡng confidence
    float iou_thres,                // Ngưỡng NMS
    const cv::Size &img_shape,      // kích thước ảnh gốc
    const cv::Size &net_shape,
    const cv::Scalar &pad,
    float scale);
