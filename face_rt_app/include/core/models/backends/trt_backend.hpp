#pragma once
#include <string>
#include <opencv2/opencv.hpp>
#include <vector>
#include "base.hpp"

// #include "core/models/backends/tensorrt_loader.hpp"

namespace core
{
    namespace models
    {
        namespace backends
        {
            class Arcface : public BaseArcFace
            {
            public:
                struct Config
                {
                    std::string rec_name{"./models/onnx/arcface_r100_v1/arcface_r100_v1.onnx"};
                    float input_mean{0.0f};
                    float input_std{1.0f};
                    bool swapRB{true};
                };

                explicit Arcface(const Config &cfg = Config());
                ~Arcface() override = default;

                // Warm up / load resources
                void prepare() override;

                // Get embedding for one face image (or stacked batch). Returns flattened embedding vector.
                std::vector<float> get_embedding(const cv::Mat &face_image) override;

            private:
                static std::vector<int> normalize_on_device(const std::vector<unsigned char> &input_cpu_buffer, void *stream, void *out_device_prt, float mean = 0.0f, float std = 1.0f, bool swapRB = false);

                // void *rec_model = nullptr;
                // TrtModel *rec_model_{nullptr};

                std::unique_ptr<TrtModel> rec_model_;
                float input_mean_{0.0f};
                float input_std_{1.0f};
                std::vector<int> input_shape_;
                bool swapRB_{false};
                int max_batch_size_{1};
                cudaStream_t stream_{};

                void *input_ptr_{nullptr};
            };

            class DetectorInfer : public BaseDetectorInfer
            {
            public:
                struct Config
                {
                    std::string det_name{"./models/onnx/yolov5s-face/yolov5s-face.onnx"};
                    std::vector<std::string> output_order{};
                };
                explicit DetectorInfer(const Config &cfg = Config());
                ~DetectorInfer() override = default;

                void prepare() override;

                // Override of BaseDetectorInfer::run. Returns a flattened buffer by default.
                std::vector<float> run(const std::vector<float> &input) override;

                std::vector<std::vector<float>> run_all(const std::vector<float> &input,
                                                        bool from_device = false,
                                                        const std::vector<int> &infer_shape = {});

            private:
                static std::vector<int> normalize_on_device_masks(const std::vector<unsigned char> &input_cpu_buffer,
                                                                  void *stream,
                                                                  void *out_device_ptr);

                void *det_model = nullptr; // TrtModel handle placeholder
                std::string model_name;
                void *stream = nullptr;
                void *input_ptr = nullptr;
                std::vector<int> input_shape;
                std::vector<std::vector<int>> out_shapes;
                std::string input_dtype; // e.g. "uint8"
                int max_batch_size = 1;
                std::vector<std::string> output_order;
                std::vector<std::string> out_names;
            };
        }
    }
}