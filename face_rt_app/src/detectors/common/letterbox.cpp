
#include "detectors/common/letterbox.hpp"

cv::Mat letterbox(const cv::Mat& img, int target_w, int target_h, float& scale, cv::Scalar& pad)
{   
    int w = img.cols, h = img.rows;
    float r = std::min((float)target_w/w, (float)target_h/h);
    int newW = (int)std::round(w * r);
    int newH = (int)std::round(h * r);

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);

    int dw = target_w - newW;
    int dh = target_h - newH;

    int top = dh/2, bottom = dh - top;
    int left = dw/2, right = dw - left;

    cv::Mat out;
    cv::copyMakeBorder(resized, out, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114,114,114));

    scale = r;
    pad = cv::Scalar((double)left, (double)top, 0);

    return out;
}

void pack_nchw(const cv::Mat& lb, float* dst)
{
    CV_Assert(lb.channels() == 3);
    int H = lb.rows, W = lb.cols;
    size_t plane = (size_t)H * W;

    float* pR = dst + 0*plane;
    float* pG = dst + 1*plane;
    float* pB = dst + 2*plane;

    // BGR → RGB: Đổi thứ tự kênh.
    // Chuẩn hóa [0,1]: Chia cho 255.
    // Lưu theo NCHW: Mỗi kênh liên tục trong bộ nhớ.  
    for (int y = 0; y < H; y++)
    {
        const uchar* row = lb.ptr<uchar>(y); // con trỏ dòng hiện tại
        for (int x = 0; x < W; x++)
        {
            float b = row[x*3 + 0] / 255.0f;  // Blue
            float g = row[x*3 + 1] / 255.0f;  // Green
            float r = row[x*3 + 2] / 255.0f;  // Red
            pR[y*W + x] = r;
            pG[y*W + x] = g;
            pB[y*W + x] = b;
        }
    }
}