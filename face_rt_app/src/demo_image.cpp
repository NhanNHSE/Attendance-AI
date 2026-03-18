// #include "detectors/yolo_trt.hpp"
// #include "opencv2/opencv.hpp"
// #include "iostream"

// int main()
// {
//     std::string engine_path = "C:/msys64/home/VanVD/face_rt_app/assets/models/yolov5s-face/yolov5s-face_640_640_fp16.plan";

//     std::string img_path = "C:/msys64/home/VanVD/face_rt_app/assets/images/VanVD1.jpg";
//     cv::Mat img = cv::imread(img_path);

//     if (img.empty())
//     {
//         std::cerr << "Cannot read Image!" << std::endl;
//         return -1;
//     }

//     std::cout << "image size : " << img.size << std::endl;

//     cv::Size net_size(640,640);
//     cv::Mat resized;
//     float scale = std::min(net_size.width / (float)img.cols, net_size.height/ (float)img.rows);
//     std::cout << "Scale: " << scale << std::endl;

//     int new_w = int(img.cols * scale);
//     int new_h = int(img.rows * scale);

//     std::cout << "new_w: " << new_w << std::endl;
//     std::cout << "new_h: " << new_h << std::endl;

//     int pad_x = (net_size.width - new_w) / 2;
//     int pad_y = (net_size.height - new_h) / 2;

//     std::cout << "pad_x: " << pad_x << std::endl;
//     std::cout << "pad_y: " << pad_y << std::endl;

//     cv::Mat letterbox(net_size, CV_8UC3, cv::Scalar(114, 114, 114));

//     // cv::resize(ảnh_nguồn, ảnh_đích, kích_thước_mới);
//     cv::resize(img, resized, cv::Size(new_w, new_h));

//     // ảnh_nguồn.copyTo(ảnh_đích(vùng_đích));
//     resized.copyTo(letterbox(cv::Rect(pad_x, pad_y, new_w, new_h)));

//     std::cout << "letterbox size : " << letterbox.size << std::endl;

//     cv::Mat input_blob;
//     // ảnh_nguồn.convertTo(ảnh_đích, kiểu_dữ_liệu, hệ_số_nhân);
//     letterbox.convertTo(input_blob, CV_32F, 1.0 / 255.0);
//     std::vector<float> input_tensor(3 * 640 * 640);
//     for (int c = 0; c < 3; ++c) {
//         for (int h = 0; h < 640; ++h) {
//             for (int w = 0; w < 640; ++w) {
//                 input_tensor[c * 640 * 640 + h * 640 + w] = input_blob.at<cv::Vec3f>(h, w)[c];
//             }
//         }
//     }

//     // Khởi tạo YoloTRT
//     YoloTRT yolo(engine_path);

//     // Chạy inference
//     std::vector<float> output;
//     if (!yolo.infer(input_tensor.data(), output)) {
//         std::cerr << "Inference fail!" << std::endl;
//         return -1;
//     }

//     std::cout << "Inference successful!" << std::endl;
//     int num = output.size() / 16;
//     auto faces = decodeYoloFace(
//         output,
//         num,
//         true, // output là cx,cy,w,h
//         0.5f, // ngưỡng confidence
//         0.4f, // ngưỡng NMS
//         img.size(),
//         net_size,
//         cv::Scalar(pad_x, pad_y),
//         scale
//     );

//     for (const auto& face : faces) {
//         cv::rectangle(img, face.bbox, cv::Scalar(0, 255, 0), 2);
//         for (const auto& pt : face.lms) {
//             cv::circle(img, pt, 2, cv::Scalar(0, 0, 255), -1);
//         }
//     }
//     std::cout << "Show";

//     cv::imshow("Result", img);
//     cv::waitKey(0);
//     return 0;
// }

#include "detectors/yolo_trt.hpp"
#include "opencv2/opencv.hpp"
#include "iostream"

int main()
{
    std::string engine_path = "C:/msys64/home/VanVD/face_rt_app/assets/models/yolov5s-face/yolov5s-face_640_640_fp16.plan";

    std::string img_path = "C:/msys64/home/VanVD/face_rt_app/assets/images/VanVD1.jpg";
    cv::Mat img = cv::imread(img_path);

    if (img.empty())
    {
        std::cerr << "Cannot read Image!" << std::endl;
        return -1;
    }

    std::cout << "image size : " << img.size << std::endl;

    cv::Size net_size(640, 640);
    cv::Mat resized;
    float scale = std::min(net_size.width / (float)img.cols, net_size.height / (float)img.rows);
    std::cout << "Scale: " << scale << std::endl;

    int new_w = int(img.cols * scale);
    int new_h = int(img.rows * scale);

    std::cout << "new_w: " << new_w << std::endl;
    std::cout << "new_h: " << new_h << std::endl;

    int pad_x = (net_size.width - new_w) / 2;
    int pad_y = (net_size.height - new_h) / 2;

    std::cout << "pad_x: " << pad_x << std::endl;
    std::cout << "pad_y: " << pad_y << std::endl;

    cv::Mat letterbox(net_size, CV_8UC3, cv::Scalar(114, 114, 114));

    // cv::resize(ảnh_nguồn, ảnh_đích, kích_thước_mới);
    cv::resize(img, resized, cv::Size(new_w, new_h));

    // ảnh_nguồn.copyTo(ảnh_đích(vùng_đích));
    resized.copyTo(letterbox(cv::Rect(pad_x, pad_y, new_w, new_h)));

    std::cout << "letterbox size : " << letterbox.size << std::endl;

    cv::Mat input_blob;
    // ảnh_nguồn.convertTo(ảnh_đích, kiểu_dữ_liệu, hệ_số_nhân);
    letterbox.convertTo(input_blob, CV_32F, 1.0 / 255.0);
    std::vector<float> input_tensor(3 * 640 * 640);
    for (int c = 0; c < 3; ++c)
    {
        for (int h = 0; h < 640; ++h)
        {
            for (int w = 0; w < 640; ++w)
            {
                input_tensor[c * 640 * 640 + h * 640 + w] = input_blob.at<cv::Vec3f>(h, w)[c];
            }
        }
    }

    // Khởi tạo YoloTRT
    YoloTRT yolo(engine_path);

    // Chạy inference
    std::vector<float> output;
    if (!yolo.infer(input_tensor.data(), output))
    {
        std::cerr << "Inference fail!" << std::endl;
        return -1;
    }

    std::cout << "Inference successful!" << std::endl;
    int num = output.size() / 16;
    auto faces = decodeYoloFace(
        output,
        num,
        true, // output là cx,cy,w,h
        0.5f, // ngưỡng confidence
        0.4f, // ngưỡng NMS
        img.size(),
        net_size,
        cv::Scalar(pad_x, pad_y),
        scale);

    for (const auto &face : faces)
    {
        cv::rectangle(img, face.bbox, cv::Scalar(0, 255, 0), 2);
        for (const auto &pt : face.lms)
        {
            cv::circle(img, pt, 2, cv::Scalar(0, 0, 255), -1);
        }
    }
    std::cout << "Show";

    cv::imshow("Result", img);
    cv::waitKey(0);
    return 0;
}
