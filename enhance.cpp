#include "enhance.hpp"

#include <cmath>
#include <algorithm>

// ---------------------------------------------------------------------------
// segmentRegions — Otsu dual-threshold → dark / mid / bright masks
// ---------------------------------------------------------------------------
void segmentRegions(const cv::Mat& gray,
                    double otsu_margin,
                    int morph_open_ksize,
                    int morph_close_ksize,
                    cv::Mat& dark_mask,
                    cv::Mat& mid_mask,
                    cv::Mat& bright_mask)
{
    CV_Assert(gray.type() == CV_8UC1);

    // 1. Otsu threshold
    cv::Mat binary;
    double T = cv::threshold(gray, binary, 0, 255,
                             cv::THRESH_BINARY | cv::THRESH_OTSU);

    // 2. Dual threshold with margin
    double low  = std::max(0.0, T - otsu_margin);
    double high = std::min(255.0, T + otsu_margin);

    dark_mask   = (gray <= low);
    bright_mask = (gray >= high);

    // 3. Morphological cleanup
    cv::Mat k_open  = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                                cv::Size(morph_open_ksize, morph_open_ksize));
    cv::Mat k_close = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                                cv::Size(morph_close_ksize, morph_close_ksize));

    if (!dark_mask.empty()) {
        cv::morphologyEx(dark_mask, dark_mask, cv::MORPH_OPEN, k_open);
        cv::morphologyEx(dark_mask, dark_mask, cv::MORPH_CLOSE, k_close);
    }
    if (!bright_mask.empty()) {
        cv::morphologyEx(bright_mask, bright_mask, cv::MORPH_OPEN, k_open);
        cv::morphologyEx(bright_mask, bright_mask, cv::MORPH_CLOSE, k_close);
    }

    // 4. Remaining pixels → mid
    mid_mask = ~(dark_mask | bright_mask);
}

// ---------------------------------------------------------------------------
// gammaCorrect — LUT-based gamma correction for CV_8UC1
// ---------------------------------------------------------------------------
cv::Mat gammaCorrect(const cv::Mat& src, double gamma)
{
    CV_Assert(src.type() == CV_8UC1);

    cv::Mat lut(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i)
        lut.at<uchar>(i) = cv::saturate_cast<uchar>(255.0 * std::pow(i / 255.0, gamma));

    cv::Mat dst;
    cv::LUT(src, lut, dst);
    return dst;
}

// ---------------------------------------------------------------------------
// blendChannels — Gaussian-softened weighted fusion
// ---------------------------------------------------------------------------
cv::Mat blendChannels(const std::vector<cv::Mat>& versions,
                      const std::vector<cv::Mat>& masks,
                      double sigma)
{
    CV_Assert(!versions.empty() && versions.size() == masks.size());

    const int n = static_cast<int>(versions.size());
    const cv::Size sz = masks[0].size();

    for (int i = 0; i < n; ++i) {
        CV_Assert(masks[i].size() == sz);
        CV_Assert(versions[i].size() == sz);
    }

    // Convert masks to float weights, apply Gaussian blur
    std::vector<cv::Mat> w(n);
    cv::Mat sum_w(sz, CV_32F, cv::Scalar(0.0));
    for (int i = 0; i < n; ++i) {
        masks[i].convertTo(w[i], CV_32F, 1.0 / 255.0);
        if (sigma > 0.0) {
            cv::GaussianBlur(w[i], w[i], cv::Size(0, 0), sigma);
        }
        cv::add(sum_w, w[i], sum_w);
    }

    // Per-pixel normalisation + weighted accumulation
    cv::Mat result(sz, CV_32F, cv::Scalar(0.0));
    for (int i = 0; i < n; ++i) {
        cv::Mat wi(sz, CV_32F);
        cv::divide(w[i], sum_w, wi);

        cv::Mat vi(sz, CV_32F);
        versions[i].convertTo(vi, CV_32F);
        cv::add(result, wi.mul(vi), result);
    }

    cv::Mat dst;
    result.convertTo(dst, CV_8U);
    return dst;
}

// ---------------------------------------------------------------------------
// visualizeMasks — coloured overlay (dark=blue, mid=green, bright=red)
// ---------------------------------------------------------------------------
cv::Mat visualizeMasks(const cv::Mat& input,
                       const cv::Mat& dark_mask,
                       const cv::Mat& mid_mask,
                       const cv::Mat& bright_mask)
{
    cv::Mat vis(input.size(), input.type(), cv::Scalar(0, 0, 0));

    vis.setTo(cv::Scalar(255, 0, 0), dark_mask);    // blue
    vis.setTo(cv::Scalar(0, 255, 0), mid_mask);     // green
    vis.setTo(cv::Scalar(0, 0, 255), bright_mask);  // red

    cv::Mat result;
    cv::addWeighted(input, 0.6, vis, 0.4, 0.0, result);
    return result;
}

// ---------------------------------------------------------------------------
// enhance — main pipeline
// ---------------------------------------------------------------------------
cv::Mat enhance(const cv::Mat& input, const EnhanceParams& p)
{
    CV_Assert(!input.empty());

    // Normalise to 3-channel BGR
    cv::Mat color_input;
    bool is_gray = (input.channels() == 1);
    if (is_gray)
        cv::cvtColor(input, color_input, cv::COLOR_GRAY2BGR);
    else
        color_input = input;

    // ---- Step 1: region segmentation (on grayscale) ----
    cv::Mat gray;
    cv::cvtColor(color_input, gray, cv::COLOR_BGR2GRAY);

    cv::Mat dark_mask, mid_mask, bright_mask;
    segmentRegions(gray,
                   p.otsu_margin,
                   p.morph_open_ksize,
                   p.morph_close_ksize,
                   dark_mask, mid_mask, bright_mask);

    // ---- Step 2: work in Lab, process L channel ----
    cv::Mat lab;
    cv::cvtColor(color_input, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> lab_chans;
    cv::split(lab, lab_chans);
    const cv::Mat L = lab_chans[0];          // keep original

    // ---- Step 3: three enhancement variants for L ----

    // (a) Dark region: gamma brightening + optional denoise
    cv::Mat L_dark = gammaCorrect(L, p.dark_gamma);
    if (p.dark_denoise_sigma > 0.0)
        cv::GaussianBlur(L_dark, L_dark, cv::Size(0, 0), p.dark_denoise_sigma);

    // (b) Mid region: standard CLAHE
    cv::Mat L_mid;
    auto clahe_mid = cv::createCLAHE(p.clahe_clip,
                                     cv::Size(p.clahe_tile, p.clahe_tile));
    clahe_mid->apply(L, L_mid);

    // (c) Bright region: gamma compression → low-clip CLAHE
    cv::Mat L_bright = gammaCorrect(L, p.bright_gamma);
    auto clahe_bright = cv::createCLAHE(p.bright_clahe_clip,
                                        cv::Size(p.clahe_tile, p.clahe_tile));
    clahe_bright->apply(L_bright, L_bright);

    // ---- Step 4: Gaussian soft blending ----
    cv::Mat L_result = blendChannels({L_dark, L_mid, L_bright},
                                     {dark_mask, mid_mask, bright_mask},
                                     p.blend_sigma);

    // ---- Step 5: merge back to BGR ----
    lab_chans[0] = L_result;
    cv::Mat result_lab;
    cv::merge(lab_chans, result_lab);

    cv::Mat result;
    cv::cvtColor(result_lab, result, cv::COLOR_Lab2BGR);

    if (is_gray) {
        cv::Mat gray_result;
        cv::cvtColor(result, gray_result, cv::COLOR_BGR2GRAY);
        return gray_result;
    }
    return result;
}
