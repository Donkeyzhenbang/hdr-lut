# HDR-LUT · Jetson Orin Nano

V3 Pro 的 CPU/CUDA 异构推理实现（CUDA v7），无需神经网络权重。CPU 负责场景分析、白平衡和曲线参数计算；CUDA 与 OpenMP 参与去噪、局部对比度融合、色彩合成和光晕抑制。

## 编译与运行

Jetson Orin Nano（SM 87），CUDA 11.4、GCC/OpenMP、Python 3、NumPy 和 OpenCV 4。编译使用 CUDA 默认流。

```sh
make
python3 enhance.py input.jpg output.png
```

仅使用 CPU 时，无需编译：

```sh
python3 enhance.py input.jpg output_cpu.png --cpu
```

应用也可从 `enhance_v3_pro_cuda` 导入 `enhance`，传入 OpenCV 读取的 H×W×3、uint8 BGR 图像，返回同尺寸 BGR 图像。CPU 路径在 `enhance_v3_pro_fast.py`。
