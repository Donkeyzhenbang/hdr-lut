"""Enhance a BGR image using the Jetson hybrid path or the CPU reference."""

import argparse
import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)
    if args.cpu:
        from enhance_v3_pro_fast import enhance
    else:
        from enhance_v3_pro_cuda import enhance
    image = cv2.imread(args.input, cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Cannot read input image")
    if not cv2.imwrite(args.output, enhance(image)):
        parser.error("Cannot write output image")


if __name__ == "__main__":
    main()
