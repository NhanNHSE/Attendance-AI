#pragma once

#include <string>
#include <vector>
#include <memory>
#include <cstddef>
#include <map>
#include <NvInfer.h>
#include <cuda_runtime.h>

namespace core
{
    namespace models
    {
        namespace backends
        {
            class HostDeviceMem
            {
            public:
                // size số lượng phần tử (không phải số byte)
                HostDeviceMem(std::size_t size, int dtype);
                ~HostDeviceMem();

                // number of by

                // size: số phần tử, không phải số byte → bạn sẽ cần nhân với element_size(dtype)
                // dtype: kiểu dữ liệu mã hoá (giống PyTorch hoặc TensorRT DataType enum)

                std::size_t nbytes() const;

                void *hostptr();

                void *devptr();

                void copy_htod_async(cudaStream_t stream);
                void copy_dtoh_async(cudaStream_t stream);

                std::size_t size; // số lượng phần tử (không phải số byte) → bạn sẽ cần nhân với element_size(dtype)
                int dtype;        // mã kiểu dữ liệu (float32, int32,...)
                void *host;       // pointer CPU
                void *device;     // pointer GPU
            };

            class TrtModel
            {
            public:
                explicit TrtModel(const std::string &engine_file);
                ~TrtModel();

                void build();
                // Run inference.
                // - input: if from_device==false, input buffer is host-side array shaped by infer_shape
                // - deflatten: whether to reshape outputs back to their shapes
                // - as_dict: if true, use out_names as keys in returned map
                // - from_device: input already resident on device
                // - infer_shape: shape for dynamic inputs (N,C,H,W)
                // Returns either a vector of output tensors (each as flattened vector<float>) or
                // a map name->tensor when as_dict is true.

                std::vector<std::vector<float>> run(
                    const std::vector<float> &input,
                    bool defatten = true,
                    bool as_dist = false,
                    bool from_device = false,
                    const std::vector<int> &infer_shape = {});

                std::map<std::string, std::vector<std::vector<float>>> run_as_dict(
                    const std::vector<float> &input,
                    bool deflatten = true,
                    bool from_device = false,
                    const std::vector<int> &infer_shape = {});

                // Getter methods
                cudaStream_t get_stream() const
                {
                    return stream_.get() ? *stream_.get() : nullptr;
                }

                std::string engine_file;
                int batch_size = 1;

                std::vector<void *> bindings;

                std::vector<std::unique_ptr<HostDeviceMem>> outputs;

                std::vector<std::vector<int>> out_shape;
                std::vector<std::string> out_names;

                // Input shapes and buffer
                std::vector<std::vector<int>> input_shapes;
                std::unique_ptr<HostDeviceMem> input;

                int max_batch_size = 1;

            private:
                std::unique_ptr<cudaStream_t> stream_{};
                std::unique_ptr<nvinfer1::IRuntime> runtime_{};
                std::unique_ptr<nvinfer1::ICudaEngine> engine_{};
                std::unique_ptr<nvinfer1::IExecutionContext> context_{};

                cudaEvent_t start_event_ = nullptr;
                cudaEvent_t end_event_ = nullptr;
            };

        }
    }
} // namespace core::models::backends