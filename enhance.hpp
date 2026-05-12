#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

struct EnhanceParams {
    // Otsu dual-threshold margin (gray levels)
    double otsu_margin = 30.0;

    // Dark region: gamma < 1 to brighten
    double dark_gamma = 0.6;
    // Gaussian denoise sigma on dark region (0 = skip)
    double dark_denoise_sigma = 1.0;

    // Bright region: gamma > 1 to suppress
    double bright_gamma = 2.0;

    // Mid-tone CLAHE parameters
    double clahe_clip = 2.0;
    int clahe_tile = 8;

    // Bright region CLAHE (lower clip for conservative enhancement)
    double bright_clahe_clip = 0.8;

    // Morphology kernel sizes (odd numbers)
    int morph_open_ksize = 3;
    int morph_close_ksize = 5;

    // Gaussian blend sigma (larger = softer transition)
    double blend_sigma = 15.0;
};

// Main enhancement entry point.
// Input: BGR or grayscale image.
// Output: enhanced BGR (or grayscale if input was grayscale).
cv::Mat enhance(const cv::Mat& input, const EnhanceParams& params = {});

// Segment the grayscale image into dark / mid / bright masks.
// Uses Otsu threshold with margin + morphological cleanup.
void segmentRegions(const cv::Mat& gray,
                    double otsu_margin,
                    int morph_open_ksize,
                    int morph_close_ksize,
                    cv::Mat& dark_mask,
                    cv::Mat& mid_mask,
                    cv::Mat& bright_mask);

// Gamma correction on an 8-bit single-channel image (LUT-based).
cv::Mat gammaCorrect(const cv::Mat& src, double gamma);

// Blend multiple enhanced L-channel versions using softened masks.
// masks should be CV_8U (0/255); sigma controls Gaussian blur on weights.
cv::Mat blendChannels(const std::vector<cv::Mat>& versions,
                      const std::vector<cv::Mat>& masks,
                      double sigma);

// Generate a colored overlay visualization of region masks.
// dark=blue, mid=green, bright=red, alpha-blended onto input.
cv::Mat visualizeMasks(const cv::Mat& input,
                       const cv::Mat& dark_mask,
                       const cv::Mat& mid_mask,
                       const cv::Mat& bright_mask);
