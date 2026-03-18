#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

void nms_cpu(const std::vector<cv::Rect>& boxes, const std::vector<float>& scores, float iou_thres, std::vector<int>& keep);