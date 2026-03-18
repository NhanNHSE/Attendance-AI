cmake_minimum_required(VERSION 3.18)
project(FaceRTApp CXX) #Đặt tên dự án là FaceRTApp, chỉ dùng ngôn ngữ C++ (không dùng C), Tạo biến PROJECT_NAME, PROJECT_SOURCE_DIR, v.v.

set(CMAKE_CXX_STANDARD 17) #Dùng C++17 làm chuẩn biên dịch.
set(CMAKE_CXX_STANDARD_REQUIRED ON) #Bắt buộc phải hỗ trợ C++17, nếu không thì lỗi.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")



# CUDA & TensorRT
# cmake_policy(SET CMP0146 OLD)  # CUDA (bỏ warning). Tạm thời dùng FindCUDA cũ
# find_package(CUDA REQUIRED)
# set(CUDA_LIB_DIR "${CUDA_TOOLKIT_ROOT_DIR}/lib/x64")
# link_directories(${CUDA_LIB_DIR})
find_package(CUDAToolkit REQUIRED)

# Nếu TensorRT không có find_package, trỏ thủ công:
set(TENSORRT_ROOT "C:/Program Files/NVIDIA Corporation/TensorRT-10.13.2.6")
include_directories(${TENSORRT_ROOT}/include)
link_directories(${TENSORRT_ROOT}/lib)

# OpenCV
find_package(OpenCV REQUIRED) #Tạo biến: ${OpenCV_INCLUDE_DIRS}, ${OpenCV_LIBS}.

# GStreamer 
set(GSTREAMER_ROOT "C:/Program Files/gstreamer/1.0/msvc_x86_64")


# === TẠO EXECUTABLE TRƯỚC ===
add_executable(
    face_rt_app
    src/main.cpp
    # src/detectors/yolo_trt.cpp
    # src/detectors/common/letterbox.cpp
    # src/detectors/common/nms.cpp
    # src/recognitions/mobilefacenet_trt.cpp
    # src/capture/capture_gst.cpp
    src/core/models/backends/tensorrt_loader.cpp

) 

# add_executable(
#     face_rt_app
#     src/main.cpp
#     src/capture/capture_gst.cpp

# ) # Tạo executable tên face_rt_app từ 4 file nguồn.

# Include dirs
target_include_directories(face_rt_app PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${TENSORRT_ROOT}/include
    ${GSTREAMER_ROOT}/include/gstreamer-1.0
    ${GSTREAMER_ROOT}/include/glib-2.0
    ${GSTREAMER_ROOT}/lib/glib-2.0/include
    ${PROJECT_SOURCE_DIR}/include
)

# === Link directories ===
target_link_directories(face_rt_app PRIVATE
    ${TENSORRT_ROOT}/lib
    ${GSTREAMER_ROOT}/lib
)

# === Link libraries ===
target_link_libraries(face_rt_app
    ${OpenCV_LIBS}

    # TensorRT
    nvinfer_10
    nvinfer_plugin_10
    nvonnxparser_10

    # CUDA (modern targets)
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt

    # GStreamer
    gstreamer-1.0
    gstapp-1.0
    glib-2.0
    gobject-2.0
)