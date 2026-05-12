#include "enhance.hpp"
#include "evaluate.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>

#include <iostream>
#include <string>
#include <cstdlib>

static void printHelp(const char* prog)
{
    std::cout <<
        "Usage: " << prog << " <input_image> [options]\n"
        "\n"
        "Options:\n"
        "  -o,  --output <path>       Output image path (default: enhanced.png)\n"
        "  -r,  --reference <path>    Reference image for PSNR/SSIM metrics\n"
        "  --margin <val>             Otsu margin (default: 30)\n"
        "  --dark-gamma <val>         Dark region gamma (default: 0.6, <1 brightens)\n"
        "  --bright-gamma <val>       Bright region gamma (default: 2.0, >1 suppresses)\n"
        "  --clahe-clip <val>         Mid-tone CLAHE clip limit (default: 2.0)\n"
        "  --clahe-tile <val>         CLAHE tile size (default: 8)\n"
        "  --bright-clip <val>        Bright region CLAHE clip limit (default: 0.8)\n"
        "  --morph-open <val>         Morph opening kernel size (default: 3)\n"
        "  --morph-close <val>        Morph closing kernel size (default: 5)\n"
        "  --blend-sigma <val>        Gaussian blend sigma (default: 15.0)\n"
        "  --denoise-sigma <val>      Dark region denoise sigma (default: 1.0)\n"
        "  --visualize <path>         Save region-mask overlay to <path>\n"
        "  --no-display               Don't show result window\n"
        "  -h, --help                 Show this help\n"
        "\n"
        "Examples:\n"
        "  " << prog << " input.jpg\n"
        "  " << prog << " input.jpg -o result.jpg --margin 40 --dark-gamma 0.5\n"
        "  " << prog << " input.jpg -r reference.jpg --visualize masks.jpg\n"
        << std::endl;
}

int main(int argc, char** argv)
{
    // ---- parse arguments ----
    if (argc < 2) { printHelp(argv[0]); return 1; }

    std::string inputPath;
    std::string outputPath   = "enhanced.png";
    std::string refPath;
    std::string visPath;
    bool noDisplay = false;

    EnhanceParams p;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);

        if (arg == "-h" || arg == "--help")        { printHelp(argv[0]); return 0; }
        else if (arg == "-o" || arg == "--output") { if (++i < argc) outputPath = argv[i]; }
        else if (arg == "-r" || arg == "--reference"){ if (++i < argc) refPath = argv[i]; }
        else if (arg == "--margin")      { if (++i < argc) p.otsu_margin     = std::stod(argv[i]); }
        else if (arg == "--dark-gamma")  { if (++i < argc) p.dark_gamma       = std::stod(argv[i]); }
        else if (arg == "--bright-gamma"){ if (++i < argc) p.bright_gamma     = std::stod(argv[i]); }
        else if (arg == "--clahe-clip")  { if (++i < argc) p.clahe_clip       = std::stod(argv[i]); }
        else if (arg == "--clahe-tile")  { if (++i < argc) p.clahe_tile       = std::stoi(argv[i]); }
        else if (arg == "--bright-clip") { if (++i < argc) p.bright_clahe_clip= std::stod(argv[i]); }
        else if (arg == "--morph-open")  { if (++i < argc) p.morph_open_ksize = std::stoi(argv[i]); }
        else if (arg == "--morph-close") { if (++i < argc) p.morph_close_ksize= std::stoi(argv[i]); }
        else if (arg == "--blend-sigma") { if (++i < argc) p.blend_sigma      = std::stod(argv[i]); }
        else if (arg == "--denoise-sigma"){if (++i < argc) p.dark_denoise_sigma=std::stod(argv[i]); }
        else if (arg == "--visualize")   { if (++i < argc) visPath = argv[i]; }
        else if (arg == "--no-display")  { noDisplay = true; }
        else if (arg[0] != '-' && inputPath.empty()) { inputPath = arg; }
    }

    if (inputPath.empty()) {
        std::cerr << "Error: no input image specified.\n";
        return 1;
    }

    // ---- read input ----
    cv::Mat input = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (input.empty()) {
        std::cerr << "Error: cannot read image: " << inputPath << "\n";
        return 1;
    }
    std::cout << "Input : " << inputPath << "  (" << input.cols << "x"
              << input.rows << ")\n";

    // ---- enhance ----
    cv::Mat result = enhance(input, p);
    cv::imwrite(outputPath, result);
    std::cout << "Output: " << outputPath << "\n";

    // ---- mask visualization (optional) ----
    if (!visPath.empty()) {
        cv::Mat gray;
        cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
        cv::Mat d, m, b;
        segmentRegions(gray, p.otsu_margin, p.morph_open_ksize, p.morph_close_ksize, d, m, b);

        cv::Mat vis = visualizeMasks(input, d, m, b);
        cv::imwrite(visPath, vis);
        std::cout << "Mask viz: " << visPath << "\n";
    }

    // ---- evaluation (if reference provided) ----
    if (!refPath.empty()) {
        cv::Mat ref = cv::imread(refPath, cv::IMREAD_COLOR);
        if (ref.empty()) {
            std::cerr << "Warning: cannot read reference: " << refPath << "\n";
        } else {
            if (ref.size() != result.size())
                cv::resize(ref, ref, result.size());

            double psnr   = computePSNR(ref, result);
            double ssim   = computeSSIM(ref, result);
            double ent_in = computeEntropy(input);
            double ent_out= computeEntropy(result);
            double ent_ref= computeEntropy(ref);

            std::cout << "\n--- Evaluation ---\n"
                      << "PSNR     : " << psnr   << " dB\n"
                      << "SSIM     : " << ssim   << "\n"
                      << "Entropy  : " << ent_in << " (input) -> "
                      << ent_out << " (enhanced)";
            if (refPath != inputPath)
                std::cout << "  [ref: " << ent_ref << "]";
            std::cout << "\n";
        }
    } else {
        // No-reference: just show entropy change
        double ent_in  = computeEntropy(input);
        double ent_out = computeEntropy(result);
        std::cout << "\n--- No-ref Metrics ---\n"
                  << "Entropy  : " << ent_in << " -> " << ent_out << "\n";
    }

    // ---- display ----
    if (!noDisplay) {
        cv::Mat display;
        cv::hconcat(input, result, display);
        cv::namedWindow("Left: input  |  Right: enhanced", cv::WINDOW_NORMAL);
        cv::imshow("Left: input  |  Right: enhanced", display);
        std::cout << "\nPress any key to close window...\n";
        cv::waitKey(0);
    }

    return 0;
}
