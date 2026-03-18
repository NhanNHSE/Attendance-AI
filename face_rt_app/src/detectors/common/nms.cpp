#include "detectors/common/nms.hpp"
#include <algorithm>
#include <numeric> 
static inline float IoU(const cv::Rect& a, const cv::Rect& b){
    int inter = (a & b).area();
    int uni = a.area() + b.area() - inter;
    return uni>0 ? (float)inter/uni : 0.f;
}


void nms_cpu(const std::vector<cv::Rect>& boxes, const std::vector<float>& scores, float iou_thres, std::vector<int>& keep)
{
    std::vector<int> idx(boxes.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int i, int j){return scores[i]>scores[j];});


    std::vector<char> sup(boxes.size(), 0);
    for(size_t _i=0; _i<idx.size(); ++_i){
        int i = idx[_i]; if (sup[i]) continue;
        keep.push_back(i);
        for(size_t _j=_i+1; _j<idx.size(); ++_j){
            int j = idx[_j]; if (sup[j]) continue;
            if (IoU(boxes[i], boxes[j]) > iou_thres) sup[j]=1;
        }
    }
}