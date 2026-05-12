#include "evaluate.hpp"

#include <opencv2/imgproc.hpp>
#include <cmath>

// ---------------------------------------------------------------------------
// PSNR
// ---------------------------------------------------------------------------
double computePSNR(const cv::Mat& I1, const cv::Mat& I2)
{
    CV_Assert(I1.size() == I2.size() && I1.type() == I2.type());

    cv::Mat diff;
    cv::absdiff(I1, I2, diff);
    diff.convertTo(diff, CV_32F);
    diff = diff.mul(diff);

    double mse = cv::sum(diff)[0] / static_cast<double>(I1.channels() * I1.total());
    if (mse <= 1e-10)
        return 100.0;

    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

// ---------------------------------------------------------------------------
// SSIM  (K1=0.01, K2=0.03, L=255)
// ---------------------------------------------------------------------------
double computeSSIM(const cv::Mat& I1, const cv::Mat& I2)
{
    CV_Assert(I1.size() == I2.size() && I1.type() == I2.type());

    const double C1 = 6.5025;   // (0.01 * 255)^2
    const double C2 = 58.5225;  // (0.03 * 255)^2

    cv::Mat f1, f2;
    I1.convertTo(f1, CV_32F);
    I2.convertTo(f2, CV_32F);

    cv::Mat f1_2 = f1.mul(f1);
    cv::Mat f2_2 = f2.mul(f2);
    cv::Mat f1f2 = f1.mul(f2);

    cv::Mat mu1, mu2;
    cv::GaussianBlur(f1,  mu1, cv::Size(11, 11), 1.5);
    cv::GaussianBlur(f2,  mu2, cv::Size(11, 11), 1.5);

    cv::Mat mu1_2  = mu1.mul(mu1);
    cv::Mat mu2_2  = mu2.mul(mu2);
    cv::Mat mu1mu2 = mu1.mul(mu2);

    cv::Mat sigma1_2, sigma2_2, sigma12;
    cv::GaussianBlur(f1_2,  sigma1_2, cv::Size(11, 11), 1.5);
    sigma1_2 -= mu1_2;

    cv::GaussianBlur(f2_2,  sigma2_2, cv::Size(11, 11), 1.5);
    sigma2_2 -= mu2_2;

    cv::GaussianBlur(f1f2, sigma12, cv::Size(11, 11), 1.5);
    sigma12 -= mu1mu2;

    cv::Mat num = (2.0 * mu1mu2 + C1).mul(2.0 * sigma12 + C2);
    cv::Mat den = (mu1_2 + mu2_2 + C1).mul(sigma1_2 + sigma2_2 + C2);

    cv::Mat ssim_map;
    cv::divide(num, den, ssim_map);

    return cv::mean(ssim_map)[0];
}

// ---------------------------------------------------------------------------
// Information Entropy (bits)
// ---------------------------------------------------------------------------
double computeEntropy(const cv::Mat& img)
{
    cv::Mat gray;
    if (img.channels() == 3)
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    else
        gray = img;

    int    bins = 256;
    float  range[] = {0.f, 256.f};
    const float* ranges = range;
    cv::Mat hist;
    cv::calcHist(&gray, 1, nullptr, cv::Mat(), hist, 1, &bins, &ranges);

    hist /= static_cast<double>(gray.total());

    double entropy = 0.0;
    for (int i = 0; i < bins; ++i) {
        float p = hist.at<float>(i);
        if (p > 0.f)
            entropy -= p * std::log2(p);
    }
    return entropy;
}
