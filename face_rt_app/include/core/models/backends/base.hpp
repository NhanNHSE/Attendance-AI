#pragma once
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace core
{
    namespace models
    {
        namespace backends
        {

            class BaseArcFace
            {
            public:
                struct Config
                {
                    std::string rec_name{"./models/onnx/arcface_r100_v1/arcface_r100_v1.onnx"};
                    float input_mean{0.0f};
                    float input_std{1.0f};
                    bool swapRB{true};
                };

                // member initializer list.
                explicit BaseArcFace(const Config &cfg = Config()) : cfg_(cfg) {};
                virtual ~BaseArcFace() = default;
                // Prepare the model / backend (load engine, allocate buffers, etc.)
                virtual void prepare() = 0;
                // Given an aligned face image, return the embedding vector (float values)
                virtual std::vector<float> get_embedding(const cv::Mat &face_image) = 0;

            protected:
                Config cfg_;
            };

            class BaseDetectorInfer
            {
            public:
                struct Config
                {
                    std::string det_name{"./models/onnx/yolov5s-face/yolov5s-face.onnx"};
                    std::vector<std::string> output_order{};
                };

                explicit BaseDetectorInfer(const Config &cfg = Config()) : det_model(nullptr), model_name(cfg.det_name), stream(nullptr), input_ptr(nullptr), input_shape(), output_order(cfg.output_order) {}

                virtual ~BaseDetectorInfer() = default;

                // Prepare loads model, allocates resources, etc.
                virtual void prepare() = 0;

                virtual std::vector<float> run(const std::vector<float> &input) = 0;

            private:
                // Backend-specific model handle (could be pointer to engine/context)
                void *det_model;
                std::string model_name;
                void *stream;
                void *input_ptr;
                std::vector<int> input_shape;
                std::vector<std::string> output_order;
            };
        }
    }
}