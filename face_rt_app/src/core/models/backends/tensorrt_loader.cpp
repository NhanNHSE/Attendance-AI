#pragma once
#include "core/models/backends/tensorrt_loader.hpp"

#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <cstring>

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>

#include <typeinfo>

namespace core
{
    namespace models
    {
        namespace backends
        {

            class Logger : public nvinfer1::ILogger
            {
            public:
                void log(Severity severity, const char *msg) noexcept override
                {
                    if (severity == Severity::kERROR || severity == Severity::kINTERNAL_ERROR)
                    {
                        std::cerr << "[TRT ERROR] " << msg << std::endl;
                    }
                    else if (severity == Severity::kWARNING)
                    {
                        std::cerr << "[TRT WARN] " << msg << std::endl;
                    }
                    else if (severity == Severity::kINFO)
                    {
                        std::cout << "[TRT INFO] " << msg << std::endl;
                    }
                }
            };

            static Logger g_logger;

            // ============================================================================
            // HostDeviceMem Implementation
            // ============================================================================

            HostDeviceMem::HostDeviceMem(std::size_t size, int dtype)
                : size(size), dtype(dtype), host(nullptr), device(nullptr)
            {
                /*

                Gợi ý cải thiện <Grok>
                // 1. Hỗ trợ dtype linh hoạt
                std::size_t element_size = (dtype == 0) ? sizeof(float) : sizeof(int32_t);
                cudaMallocHost(&host, size * element_size);
                // 2. Dùng RAII wrapper (tùy chọn)
                class PinnedPtr {  dùng unique_ptr + custom deleter };
                // 3. Kiểm tra dtype hợp lệ
                if (dtype != 0) throw std::invalid_argument("Only float supported");

                */
                try
                {
                    cudaError_t err = cudaMallocHost(&host, size * 4);
                    if (err != cudaSuccess)
                    {
                        std::cerr << "cudaMallocHost failed: " << cudaGetErrorString(err) << std::endl;
                        throw std::runtime_error("Failed to allocate pinned host memory");
                    }

                    err = cudaMalloc(&device, size * 4);
                    if (err != cudaSuccess)
                    {
                        std::cerr << "cudaMalloc failed: " << cudaGetErrorString(err) << std::endl;
                        cudaFreeHost(host); // Dọn dẹp host đã cấp phát
                        host = nullptr;
                        throw std::runtime_error("Failed to allocate device memory");
                    }
                }
                catch (const std::exception &e)
                {
                    std::cerr << "HostDeviceMem allocation error: " << e.what() << std::endl;
                    host = nullptr;
                    device = nullptr;
                    throw;
                }
            }

            HostDeviceMem::~HostDeviceMem()
            {
                if (host)
                {
                    cudaError_t err = cudaFreeHost(host);
                    if (err != cudaSuccess)
                    {
                        std::cerr << "cudaFreeHost failed: " << cudaGetErrorString(err) << std::endl;
                    }
                    host = nullptr;
                }
                if (device)
                {
                    cudaError_t err = cudaFree(device);
                    if (err != cudaSuccess)
                    {
                        std::cerr << "cudaFree failed: " << cudaGetErrorString(err) << std::endl;
                    }
                    device = nullptr;
                }
            }

            std::size_t HostDeviceMem::nbytes() const
            {
                return size * 4;
            }

            void *HostDeviceMem::hostptr()
            {
                return host;
            }

            void *HostDeviceMem::devptr()
            {
                return device;
            }

            void HostDeviceMem::copy_htod_async(cudaStream_t stream)
            {
                if (!host || !device)
                {
                    std::cerr << "HostDeviceMem::copy_htod_async - invalid pointers" << std::endl;
                    return;
                }

                if (!stream)
                {
                    std::cerr << "HostDeviceMem::copy_htod_async - null stream" << std::endl;
                    return;
                }

                cudaError_t err = cudaMemcpyAsync(
                    device,
                    host,
                    nbytes(),
                    cudaMemcpyHostToDevice, // direction
                    stream);
                if (err != cudaSuccess)
                {
                    std::cerr << "cudaMemcpyAsync (H2D) failed: "
                              << cudaGetErrorString(err) << std::endl;
                }
            }

            void HostDeviceMem::copy_dtoh_async(cudaStream_t stream)
            {
                if (!host || !device)
                {
                    std::cerr << "HostDeviceMem::copy_dtoh_async - invalid pointers" << std::endl;
                    return;
                }

                if (!stream)
                {
                    std::cerr << "HostDeviceMem::copy_dtoh_async - null stream" << std::endl;
                    return;
                }

                cudaError_t err = cudaMemcpyAsync(
                    host,   // dst: pinned CPU
                    device, // src: GPU
                    nbytes(),
                    cudaMemcpyDeviceToHost,
                    stream);

                if (err != cudaSuccess)
                {
                    std::cerr << "cudaMemcpyAsync (D2H) failed: "
                              << cudaGetErrorString(err) << std::endl;
                }
            }

            // ============================================================================
            // TrtModel Implementation
            // ============================================================================

            TrtModel::TrtModel(const std::string &engine_file)
                : engine_file(engine_file),
                  batch_size(1),
                  max_batch_size(1)
            {
                std::cout << "TrtModel::ctor - engine_file: " << engine_file << std::endl;
            }

            TrtModel::~TrtModel()
            {

                if (start_event_)
                {
                    cudaError_t err = cudaEventDestroy(start_event_); // Không cần cast!
                    if (err != cudaSuccess)
                        std::cerr << "cudaEventDestroy (start) failed: " << cudaGetErrorString(err) << std::endl;
                    start_event_ = nullptr;
                }

                if (end_event_)
                {
                    cudaError_t err = cudaEventDestroy(end_event_); // Không cần cast!
                    if (err != cudaSuccess)
                        std::cerr << "cudaEventDestroy (end) failed: " << cudaGetErrorString(err) << std::endl;
                    end_event_ = nullptr;
                }

                // 2. Hủy các buffer GPU (từ cudaMalloc trong HostDeviceMem)
                // → outputs[i]->devptr() đã được push vào bindings
                // → hoặc bạn có vector riêng → hủy ở đây
                // (Nếu HostDeviceMem tự hủy devptr thì bỏ phần này)

                // Nếu bạn dùng HostDeviceMem có tự hủy (khuyên dùng), thì KHÔNG CẦN gì ở đây
                // Vì std::unique_ptr<HostDeviceMem> sẽ tự gọi ~HostDeviceMem() → cudaFree

                // 3. TẤT CẢ CÁI SAU ĐÂY → TỰ ĐỘNG HỦY, KHÔNG CẦN LÀM GÌ!
                // runtime_   → unique_ptr → delete → ~IRuntime()        (TRT 10+ tự động)
                // engine_    → unique_ptr → ~ICudaEngine()
                // context_   → unique_ptr → ~IExecutionContext()
                // stream_    → unique_ptr<cudaStream_t> → lỗi! (xem bên dưới)

                // CHỈ CÒN 1 VẤN ĐỀ DUY NHẤT: stream_ chưa có deleter!
            }

            void TrtModel::build()
            {
                std::cout << "TrtModel::build() called." << std::endl;

                try
                {
                    // ====== 1. Kiểm tra file engine ======
                    if (engine_file.empty())
                    {
                        throw std::runtime_error("Engine file path is empty");
                    }

                    std::ifstream file_check(engine_file, std::ios::binary); // Đọc file nhị phân
                    if (!file_check.good())                                  // Kiểm tra xem file có tồn tại hay không
                    {
                        throw std::runtime_error("Engine file does not exist: " + engine_file);
                    }

                    // ====== 2. Đọc engine file ======
                    file_check.seekg(0, std::ios::end);         // Dịch con trỏ đọc (get pointer) tới cuối file với mục đích là xác định kích thước file
                    std::size_t file_size = file_check.tellg(); // trả về vị trí hiện tại của con trỏ (tức bằng kích thước file khi con trỏ ở cuối).
                    file_check.seekg(0, std::ios::beg);         // Quy con trỏ về đầu file để đọc lại từ đầu

                    // Nếu file quá lớn có thể ném std::bad_alloc.

                    if (file_size == 0)
                    {
                        throw std::runtime_error("Engine file is empty: " + engine_file);
                    }

                    std::vector<char> engine_data_buffer(file_size);       // tạo 1 vector có size phần tử lưu dữ liệu file. giúp tự
                    file_check.read(engine_data_buffer.data(), file_size); // read() đọc file_size byte vào engine_data_buffer, Hàm trả file stream
                    if (!file_check)
                    {
                        throw std::runtime_error("Failed to read engine file: " + engine_file);
                    }
                    file_check.close();

                    std::cout << "[INFO] Engine file loaded: " << file_size << " bytes" << std::endl;

                    // ====== 3. Tạo TensorRT Runtime ======
                    runtime_.reset(nvinfer1::createInferRuntime(g_logger));
                    if (!runtime_)
                    {
                        throw std::runtime_error("Failed to create TensorRT runtime");
                    }
                    std::cout << "[INFO] TensorRT runtime created successfully" << std::endl;

                    // ====== 4. Deserialize Engine từ file ======
                    engine_.reset(runtime_->deserializeCudaEngine(engine_data_buffer.data(), file_size));
                    if (!engine_)
                    {
                        throw std::runtime_error("Failed to deserialize TensorRT engine");
                    }
                    std::cout << "[INFO] TensorRT engine deserialized successfully" << std::endl;

                    // ====== 6. Tạo Execution Context ======
                    context_.reset(engine_->createExecutionContext());
                    if (!context_)
                    {
                        throw std::runtime_error("Failed to create execution context");
                    }
                    std::cout << "[INFO] Execution context created successfully" << std::endl;

                    // ====== 7. Lấy thông tin Engine (TensorRT 10+ API) ======
                    int num_io_tensors = engine_->getNbIOTensors();
                    std::cout << "[INFO] Number of I/O tensors: " << num_io_tensors << std::endl;

                    bindings.resize(num_io_tensors, nullptr);

                    // Lặp qua tất cả các IO tensors
                    for (int i = 0; i < num_io_tensors; ++i)
                    {
                        const char *tensor_name = engine_->getIOTensorName(i);
                        nvinfer1::TensorIOMode io_mode = engine_->getTensorIOMode(tensor_name);
                        nvinfer1::Dims dims = engine_->getTensorShape(tensor_name);

                        // Tính toán kích thước (bỏ qua batch dimension nếu có)
                        int size = 1;
                        for (int j = 0; j < dims.nbDims; ++j)
                        {
                            if (dims.d[j] > 0)
                                size *= dims.d[j];
                        }

                        bool is_input = (io_mode == nvinfer1::TensorIOMode::kINPUT);
                        std::cout << "[INFO] Tensor " << i << " - '" << tensor_name << "' - "
                                  << (is_input ? "INPUT" : "OUTPUT")
                                  << " - Size: " << size << std::endl;

                        if (is_input)
                        {
                            // Lưu input shape
                            input_shapes.push_back({dims.d, dims.d + dims.nbDims});

                            // Tạo input buffer
                            if (!input)
                            {
                                input = std::make_unique<HostDeviceMem>(size, 0); // dtype=0 for float
                                bindings[i] = input->devptr();
                            }

                            std::cout << "[INFO] Input shape: ";
                            for (int dim : input_shapes.back())
                                std::cout << dim << " ";
                            std::cout << std::endl;
                        }
                        // Nếu là output, tạo HostDeviceMem
                        else
                        {
                            auto mem = std::make_unique<HostDeviceMem>(size, 0); // dtype=0 for float
                            bindings[i] = mem->devptr();
                            outputs.push_back(std::move(mem));

                            std::cout << "dims.nbDims = " << dims.nbDims << std::endl;
                            std::cout << "dims.d pointer = " << dims.d << std::endl;
                            std::cout << "dims.d type = " << typeid(dims.d[0]).name() << std::endl;

                            std::cout << "dims: [ ";
                            for (int i = 0; i < dims.nbDims; i++)
                            {
                                std::cout << dims.d[i] << " ";
                            }
                            std::cout << "]" << std::endl;

                            // Lưu shape và name
                            out_shape.push_back({dims.d, dims.d + dims.nbDims});
                            out_names.push_back(tensor_name);
                        }
                    }

                    // ====== 8. Lấy max batch size (nếu có profile) ======
                    if (engine_->getNbOptimizationProfiles() > 0)
                    {
                        const char *input_name = engine_->getIOTensorName(0);
                        nvinfer1::Dims max_shape = engine_->getProfileShape(input_name, 0, nvinfer1::OptProfileSelector::kMAX);
                        if (max_shape.nbDims > 0 && max_shape.d[0] > 0)
                        {
                            max_batch_size = max_shape.d[0];
                            std::cout << "[INFO] Max batch size: " << max_batch_size << std::endl;
                        }
                    }

                    stream_ = std::make_unique<cudaStream_t>();
                    cudaError_t err = cudaStreamCreate(stream_.get());
                    if (err != cudaSuccess)
                    {
                        throw std::runtime_error(std::string("cudaStreamCreate failed: ") +
                                                 cudaGetErrorString(err));
                    }
                    std::cout << "[INFO] CUDA stream created successfully" << std::endl;

                    // ====== 10. Tạo CUDA Events cho timing ======
                    err = cudaEventCreate(&start_event_);
                    if (err != cudaSuccess)
                    {
                        throw std::runtime_error(std::string("cudaEventCreate (start) failed: ") +
                                                 cudaGetErrorString(err));
                    }

                    err = cudaEventCreate(&end_event_);
                    if (err != cudaSuccess)
                    {
                        cudaEventDestroy(start_event_);
                        start_event_ = nullptr;
                        throw std::runtime_error(std::string("cudaEventCreate (end) failed: ") +
                                                 cudaGetErrorString(err));
                    }
                    std::cout << "[INFO] CUDA events created successfully" << std::endl;

                    std::cout << "TrtModel::build() completed successfully!" << std::endl;
                }
                catch (const std::exception &e)
                {
                    std::cerr << "[ERROR] TrtModel::build() failed: " << e.what() << std::endl;
                    // Cleanup on error
                    context_.reset();
                    engine_.reset();
                    runtime_.reset();
                    throw;
                }
            }

            std::vector<std::vector<float>> TrtModel::run(
                const std::vector<float> &input,
                bool defatten,
                bool as_dist,
                bool from_device,
                const std::vector<int> &infer_shape)
            {
                if (!engine_ || !context_ || !stream_)
                {
                    throw std::runtime_error("TrtModel not initialized. Call build() first.");
                }

                try
                {
                    // ====== 1. Lấy thông tin input tensor ======
                    const char *input_name = engine_->getIOTensorName(0);
                    nvinfer1::Dims input_dims = engine_->getTensorShape(input_name);

                    // Tính toán kích thước input
                    int input_size = 1;
                    for (int i = 0; i < input_dims.nbDims; ++i)
                    {
                        if (input_dims.d[i] > 0)
                            input_size *= input_dims.d[i];
                    }

                    std::cout << "[INFO] Input tensor name: " << input_name << std::endl;
                    std::cout << "[INFO] Input size: " << input_size << std::endl;

                    // ====== 2. Chuẩn bị input buffer ======
                    HostDeviceMem input_buffer(input_size, 0); // dtype=0 for float

                    if (!from_device)
                    {
                        // Copy từ host input vào buffer
                        if (input.size() != input_size)
                        {
                            throw std::runtime_error("Input size mismatch: expected " +
                                                     std::to_string(input_size) +
                                                     " but got " + std::to_string(input.size()));
                        }

                        std::memcpy(input_buffer.hostptr(), input.data(), input_size * sizeof(float));
                        std::cout << "[INFO] Input data copied to host buffer" << std::endl;
                    }

                    // ====== 3. Copy input từ host → device ======
                    input_buffer.copy_htod_async(*stream_);
                    std::cout << "[INFO] Input data copied to device (async)" << std::endl;

                    // ====== 4. Set input tensor address ======
                    nvinfer1::Dims shape = infer_shape.empty() ? input_dims : nvinfer1::Dims{static_cast<int32_t>(infer_shape.size()), {infer_shape.data()[0], infer_shape.data()[1], infer_shape.data()[2], infer_shape.data()[3]}};

                    context_->setInputShape(input_name, shape);
                    context_->setTensorAddress(input_name, input_buffer.devptr());

                    std::cout << "[INFO] Input tensor shape and address set" << std::endl;

                    // ====== 5. Set output tensor addresses ======
                    for (size_t i = 0; i < outputs.size(); ++i)
                    {
                        const char *output_name = out_names[i].c_str();
                        context_->setTensorAddress(output_name, outputs[i]->devptr());
                    }
                    std::cout << "[INFO] Output tensor addresses set" << std::endl;

                    // ====== 6. Record start event ======
                    cudaError_t err = cudaEventRecord(start_event_, *stream_);
                    if (err != cudaSuccess)
                    {
                        throw std::runtime_error(std::string("cudaEventRecord (start) failed: ") +
                                                 cudaGetErrorString(err));
                    }

                    // ====== 7. Thực thi inference ======
                    bool success = context_->enqueueV3(*stream_);
                    if (!success)
                    {
                        throw std::runtime_error("Failed to enqueue inference");
                    }
                    std::cout << "[INFO] Inference enqueued" << std::endl;

                    // ====== 8. Record end event ======
                    err = cudaEventRecord(end_event_, *stream_);
                    if (err != cudaSuccess)
                    {
                        throw std::runtime_error(std::string("cudaEventRecord (end) failed: ") +
                                                 cudaGetErrorString(err));
                    }

                    // ====== 9. Copy output từ device → host (async) ======
                    for (size_t i = 0; i < outputs.size(); ++i)
                    {
                        outputs[i]->copy_dtoh_async(*stream_);
                    }
                    std::cout << "[INFO] Output data copies to host (async)" << std::endl;

                    // ====== 10. Đồng bộ stream ======
                    err = cudaStreamSynchronize(*stream_);
                    if (err != cudaSuccess)
                    {
                        throw std::runtime_error(std::string("cudaStreamSynchronize failed: ") +
                                                 cudaGetErrorString(err));
                    }
                    std::cout << "[INFO] Stream synchronized" << std::endl;

                    // ====== 11. Tính toán inference time ======
                    float inference_ms = 0.0f;
                    err = cudaEventElapsedTime(&inference_ms, start_event_, end_event_);
                    if (err == cudaSuccess)
                    {
                        std::cout << "[INFO] Inference time: " << inference_ms << " ms" << std::endl;
                    }

                    // ====== 12. Trích xuất output ======
                    std::vector<std::vector<float>> result_outputs;

                    for (size_t i = 0; i < outputs.size(); ++i)
                    {
                        float *output_host = static_cast<float *>(outputs[i]->hostptr());
                        int output_size = outputs[i]->nbytes() / sizeof(float);

                        std::vector<float> output_vec(output_host, output_host + output_size);
                        result_outputs.push_back(output_vec);

                        std::cout << "[INFO] Output " << i << " extracted: " << output_size << " elements" << std::endl;
                    }

                    // ====== 13. Reshape output nếu cần ======
                    if (defatten && !out_shape.empty())
                    {
                        for (size_t i = 0; i < result_outputs.size(); ++i)
                        {
                            // Có thể thêm logic reshape ở đây nếu cần
                            std::cout << "[INFO] Output " << i << " shape: ";
                            for (int dim : out_shape[i])
                            {
                                std::cout << dim << " ";
                            }
                            std::cout << std::endl;
                        }
                    }

                    std::cout << "[INFO] run() completed successfully" << std::endl;
                    return result_outputs;
                }
                catch (const std::exception &e)
                {
                    std::cerr << "[ERROR] run() failed: " << e.what() << std::endl;
                    throw;
                }
            }

            std::map<std::string, std::vector<std::vector<float>>> TrtModel::run_as_dict(
                const std::vector<float> &input,
                bool deflatten,
                bool from_device,
                const std::vector<int> &infer_shape)
            {
                // Gọi run() với tham số as_dict=false (ta xử lý dict ở đây)
                std::vector<std::vector<float>> outputs_vec = run(input, deflatten, false, from_device, infer_shape);

                // Chuyển đổi vector → map với tensor names làm key
                std::map<std::string, std::vector<std::vector<float>>> result_map;

                for (size_t i = 0; i < outputs_vec.size(); ++i)
                {
                    if (i < out_names.size())
                    {
                        result_map[out_names[i]] = {outputs_vec[i]};
                        std::cout << "[INFO] Output mapped: " << out_names[i] << " ("
                                  << outputs_vec[i].size() << " elements)" << std::endl;
                    }
                }

                std::cout << "[INFO] run_as_dict() completed successfully" << std::endl;
                return result_map;
            }

        }
    }
}