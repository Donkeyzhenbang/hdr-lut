#pragma once

#include <opencv2/core.hpp>

// Peak Signal-to-Noise Ratio (dB). Higher is better.
// Requires img1 and img2 to have the same size and type.
double computePSNR(const cv::Mat& img1, const cv::Mat& img2);

// Structural Similarity Index. Range [0, 1], higher is better.
// Uses default constants K1=0.01, K2=0.03, window=11x11, sigma=1.5.
double computeSSIM(const cv::Mat& img1, const cv::Mat& img2);

// Information entropy (bits). Higher = more information content.
// Works on grayscale; color images are converted internally.
double computeEntropy(const cv::Mat& img);
