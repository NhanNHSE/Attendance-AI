// #pragma once
// #include <opencv2/opencv.hpp>
// #include <vector>

// cv::Mat letterbox(cv::Mat& img, int target_w, int target_h, float& scale, cv::Scalar& pad);
// void pack_nchw(const cv::Mat& lb, float* dst);


#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
// Letterbox to target size while keeping aspect ratio; pad with 114
// Returns: resized image, scale, and padding (left, top)
cv::Mat letterbox(const cv::Mat& img, int target_w, int target_h, float& scale, cv::Scalar& pad);
// Pack 1 image (letterboxed) to NCHW float [0,1]
void pack_nchw(const cv::Mat& lb, float* dst);