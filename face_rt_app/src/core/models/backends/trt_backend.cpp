

#include "core/models/backends/trt_backend.hpp"
#include "core/models/backends/tensorrt_loader.hpp"

#include <iostream>
#include <stdexcept>
#include <cstring>
#include <algorithm>

namespace core
{
    namespace models
    {
        namespace backends

        {
            // ============================================================================
            // Normalize function - on device using CUDA kernels
            // ============================================================================
            // TODO: Implement actual CUDA kernels for normalization
            // For now, this is a CPU-based placeholder
            static void normalize_image_cpu(const cv::Mat &img, std::vector<float> &output,
                                            float mean, float std, bool swapRB)
            {
                int height = img.rows;
                int width = img.cols;
                int channels = img.channels();

                output.clear();
                output.resize(1 * channels * height * width);

                for (int c = 0; c < channels; ++c)
                {
                    int src_c = swapRB && c < 3 ? (2 - c) : c;
                    for (int h = 0; h < height; ++h)
                    {
                        for (int w = 0; w < width; ++w)
                        {
                            uint8_t pixel_val = img.at<cv::Vec3b>(h, w)[src_c];
                            float normalized = (static_cast<float>(pixel_val) - mean) / std;
                            output[c * height * width + h * width + w] = normalized;
                        }
                    }
                }
            }

            // Arcface::Arcface(const Config &cfg) : BaseArcFace()
            // {
            //     cfg_.rec_name = cfg.rec_name;
            //     cfg_.input_mean = cfg.input_mean;
            //     cfg_.input_std = cfg.input_std;
            //     cfg_.swapRB = cfg.swapRB;

            //     rec_model_ = new TrtModel(cfg.rec_name);
            //     input_mean_ = cfg.input_mean;
            //     input_std_ = cfg.input_std;
            //     input_shape_.clear();
            //     swapRB_ = cfg.swapRB;
            //     max_batch_size_ = 1;
            //     stream_ = nullptr;
            //     input_ptr_ = nullptr;
            // }

            Arcface::Arcface(const Config &cfg)
                : BaseArcFace(),
                  rec_model_(std::make_unique<TrtModel>(cfg.rec_name)),
                  input_mean_(cfg.input_mean),
                  input_std_(cfg.input_std),
                  swapRB_(cfg.swapRB),
                  input_shape_(),
                  max_batch_size_(1),
                  stream_(nullptr),
                  input_ptr_(nullptr)
            {
                // RAII: unique_ptr automatically manages TrtModel lifetime
                // cfg_ is inherited from BaseArcFace, initialize manually if needed
            }

            void Arcface::prepare()
            {
                std::cout << "Arcface::prepare() - loading TensorRT engine..." << std::endl;
                if (!rec_model_)
                {
                    throw std::runtime_error("rec_model_ is null");
                }

                // Build the TensorRT model (load engine, create context, allocate buffers)
                rec_model_->build();

                std::cout << "✓ TensorRT engine loaded successfully" << std::endl;
                std::cout << "  Max batch size: " << rec_model_->max_batch_size << std::endl;
                std::cout << "  Number of outputs: " << rec_model_->outputs.size() << std::endl;
                std::cout << "  Number of input shapes: " << rec_model_->input_shapes.size() << std::endl;

                // Get input shape from the loaded engine
                if (!rec_model_->input_shapes.empty())
                {
                    input_shape_ = rec_model_->input_shapes[0];
                    std::cout << "  Input shape: ";
                    for (int dim : input_shape_)
                        std::cout << dim << " ";
                    std::cout << std::endl;
                }
                else
                {
                    // Fallback to default shape for face recognition
                    input_shape_ = {1, 3, 112, 112};
                    std::cout << "  Input shape (default): ";
                    for (int dim : input_shape_)
                        std::cout << dim << " ";
                    std::cout << std::endl;
                }

                max_batch_size_ = rec_model_->max_batch_size;
                // Note: stream_ is private in TrtModel, no need to save
                // TrtModel manages stream internally in run()
                stream_ = rec_model_->get_stream();
                input_ptr_ = rec_model_->input.get();

                std::cout
                    << "Arcface::prepare() - engine loaded. Input shape: ";
                for (int s : input_shape_)
                    std::cout << s << " ";
                std::cout << std::endl;
            }

            std::vector<float> Arcface::get_embedding(const cv::Mat &face_image)
            {
                if (!rec_model_)
                {
                    throw std::runtime_error("rec_model_ is null. Call prepare() first.");
                }

                std::cout << "Arcface::get_embedding() - processing face image..." << std::endl;

                // ====== Step 1: Validate input ======
                if (face_image.empty())
                {
                    throw std::runtime_error("Input face image is empty");
                }

                if (face_image.channels() != 3)
                {
                    throw std::runtime_error("Input face image must have 3 channels (BGR/RGB)");
                }

                std::cout << "  Input image size: " << face_image.cols << "x" << face_image.rows << std::endl;

                // ====== Step 2: Normalize image ======
                // Expected input shape: [1, 3, 112, 112] (NCHW format)
                std::vector<float> normalized_data;
                normalize_image_cpu(face_image, normalized_data, input_mean_, input_std_, swapRB_);

                std::cout << "  Image normalized: " << normalized_data.size() << " elements" << std::endl;

                // ====== Step 3: Run inference ======
                std::vector<std::vector<float>> inference_output = rec_model_->run(
                    normalized_data,
                    true,  // deflatten
                    false, // as_dict
                    false  // from_device
                );

                std::cout << "  Inference completed. Number of outputs: " << inference_output.size() << std::endl;

                // ====== Step 4: Extract embedding ======
                // Typically, face recognition models output a single vector (embedding)
                if (inference_output.empty())
                {
                    throw std::runtime_error("Inference produced no output");
                }

                std::vector<float> embedding = inference_output[0];

                std::cout << "  Embedding size: " << embedding.size() << " dimensions" << std::endl;
                std::cout << "  First 10 values: ";
                for (size_t i = 0; i < std::min(size_t(10), embedding.size()); ++i)
                {
                    std::cout << embedding[i] << " ";
                }
                std::cout << "..." << std::endl;

                // ====== Step 5: Optional - Normalize embedding (L2 normalization) ======
                // Many face recognition systems use L2-normalized embeddings
                float norm = 0.0f;
                for (float val : embedding)
                {
                    norm += val * val;
                }
                norm = std::sqrt(norm);

                if (norm > 1e-6f)
                {
                    for (float &val : embedding)
                    {
                        val /= norm;
                    }
                    std::cout << "  Embedding L2-normalized (norm was " << norm << ")" << std::endl;
                }

                return embedding;
            }
        }
    }
}