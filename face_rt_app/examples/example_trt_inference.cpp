#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include "core/models/backends/tensorrt_loader.hpp"

using namespace core::models::backends;

/**
 * Ví dụ sử dụng TensorRT Inference Engine
 *
 * Bước 1: Tạo đối tượng TrtModel với đường dẫn engine file
 * Bước 2: Gọi build() để khởi tạo engine, context, stream
 * Bước 3: Gọi run() hoặc run_as_dict() để thực hiện inference
 * Bước 4: Xử lý output
 */

int main(int argc, char **argv)
{
    try
    {
        std::cout << "====== TensorRT Inference Example ======" << std::endl;

        // ========== STEP 1: Khởi tạo TrtModel ==========
        std::string engine_path = "C:/msys64/home/VanVD/face_rt_app/assets/models/yolov5s-face/yolov5s-face_640_640_fp16.plan";

        std::cout
            << "\n[Step 1] Initializing TrtModel..." << std::endl;
        TrtModel model(engine_path);

        // ========== STEP 2: Build (tải engine, tạo context, stream) ==========
        std::cout << "\n[Step 2] Building TrtModel..." << std::endl;
        model.build();

        std::cout << "✓ TrtModel built successfully!" << std::endl;
        std::cout << "  - Engine file: " << engine_path << std::endl;
        std::cout << "  - Max batch size: " << model.max_batch_size << std::endl;
        std::cout << "  - TensorRT 10+: " << (model.trt10 ? "Yes" : "No") << std::endl;
        std::cout << "  - Output tensors: " << model.outputs.size() << std::endl;
        for (size_t i = 0; i < model.out_names.size(); ++i)
        {
            std::cout << "    [" << i << "] " << model.out_names[i];
            if (i < model.out_shape.size())
            {
                std::cout << " (Shape: ";
                for (int dim : model.out_shape[i])
                    std::cout << dim << " ";
                std::cout << ")";
            }
            std::cout << std::endl;
        }

        // ========== STEP 3A: Tạo input data (dummy) ==========
        std::cout << "\n[Step 3A] Creating input data..." << std::endl;

        // Giả sử input shape là 1x3x112x112 (batch=1, channels=3, H=112, W=112)
        int batch_size = 1;
        int channels = 3;
        int height = 112;
        int width = 112;
        int input_size = batch_size * channels * height * width;

        std::vector<float> input_data(input_size);

        // Tạo dummy data (trong thực tế sẽ là ảnh thực)
        for (int i = 0; i < input_size; ++i)
        {
            input_data[i] = static_cast<float>(rand()) / RAND_MAX; // Random values [0, 1]
        }

        std::cout << "✓ Input data created: " << input_size << " elements" << std::endl;
        std::cout << "  Input shape: " << batch_size << "x" << channels << "x" << height << "x" << width << std::endl;

        // ========== STEP 3B: Thực hiện inference với run() ==========
        std::cout << "\n[Step 3B] Running inference (run method)..." << std::endl;

        std::vector<std::vector<float>> outputs = model.run(input_data);

        std::cout << "✓ Inference completed!" << std::endl;
        std::cout << "  Number of output tensors: " << outputs.size() << std::endl;

        for (size_t i = 0; i < outputs.size(); ++i)
        {
            std::cout << "\n  Output [" << i << "] (" << model.out_names[i] << ")" << std::endl;
            std::cout << "    Size: " << outputs[i].size() << " elements" << std::endl;
            std::cout << "    First 10 values: ";
            for (size_t j = 0; j < std::min(size_t(10), outputs[i].size()); ++j)
            {
                std::cout << outputs[i][j] << " ";
            }
            std::cout << "..." << std::endl;
        }

        // ========== STEP 4A: Thực hiện inference với run_as_dict() ==========
        std::cout << "\n[Step 4A] Running inference (run_as_dict method)..." << std::endl;

        // Tạo input data mới để test
        std::vector<float> input_data2(input_size);
        for (int i = 0; i < input_size; ++i)
        {
            input_data2[i] = 0.5f; // Constant value 0.5
        }

        auto outputs_dict = model.run_as_dict(input_data2);

        std::cout << "✓ Inference with run_as_dict completed!" << std::endl;
        std::cout << "  Output map size: " << outputs_dict.size() << std::endl;

        for (const auto &pair : outputs_dict)
        {
            std::cout << "\n  [" << pair.first << "]" << std::endl;
            for (size_t i = 0; i < pair.second.size(); ++i)
            {
                std::cout << "    Tensor " << i << ": " << pair.second[i].size() << " elements" << std::endl;
                if (!pair.second[i].empty())
                {
                    std::cout << "    First value: " << pair.second[i][0] << std::endl;
                }
            }
        }

        // ========== STEP 5: Tính toán statistics ==========
        std::cout << "\n[Step 5] Computing output statistics..." << std::endl;

        for (size_t i = 0; i < outputs.size(); ++i)
        {
            float min_val = outputs[i][0];
            float max_val = outputs[i][0];
            float sum_val = 0.0f;

            for (float val : outputs[i])
            {
                min_val = std::min(min_val, val);
                max_val = std::max(max_val, val);
                sum_val += val;
            }

            float mean_val = sum_val / outputs[i].size();

            std::cout << "\n  Output [" << i << "] Statistics:" << std::endl;
            std::cout << "    Min: " << min_val << std::endl;
            std::cout << "    Max: " << max_val << std::endl;
            std::cout << "    Mean: " << mean_val << std::endl;
        }

        std::cout << "\n====== Example Completed Successfully! ======" << std::endl;
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "\n[ERROR] Exception caught: " << e.what() << std::endl;
        return 1;
    }
}

/**
 * Cách biên dịch:
 *
 * g++ -std=c++17 -I./include example_trt_inference.cpp \
 *     src/core/models/backends/tensorrt_loader.cpp \
 *     -o example_trt_inference \
 *     -lnvinfer -lnvonnxparser -lcudart -lcuda -lopencv_core -lopencv_imgproc
 *
 * Cách chạy:
 * ./example_trt_inference
 *
 * Ghi chú:
 * - Đảm bảo đường dẫn engine_path trỏ đến file .plan thực sự
 * - Cần có các library: TensorRT, CUDA, OpenCV được cài đặt
 * - Input shape phải khớp với input shape của model
 */
