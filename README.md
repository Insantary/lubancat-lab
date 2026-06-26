# 嵌入式开发实验：内核模块 + 车牌识别

平台：LubanCat LBC1（RK3566，Debian buster，Python 3.7，aarch64）

## 任务一：Linux 内核模块

文件：`hellomodule.c` / `Makefile`

在板子上编译并加载，`dmesg` 可看到 `name: zhao Yujie`。

```bash
make
sudo insmod hellomodule.ko
dmesg | grep "zhao Yujie"
```

## 任务二：车牌识别（LPRNet + ONNX）

文件：`plate_detect.py`

使用 LPRNet ONNX 模型识别蓝色车牌中的数字和字母。

### 依赖

```bash
pip3 install onnxruntime==1.14.1 opencv-python-headless numpy --user
```

### 模型

从 Rockchip 模型库下载 `lprnet.onnx`，放到 `/home/cat/lprnet.onnx`。

### 运行

```bash
python3 plate_detect.py
```

摄像头接 `/dev/video9`，将蓝色车牌对准摄像头，输出识别到的数字字母组合。

### 识别流程

1. HSV 颜色检测定位蓝色车牌区域
2. ROI 裁剪 → 放大锐化 → 缩回 94×24 输入模型
3. LPRNet ONNX 推理 → CTC greedy decode
4. 滑动窗口投票（10帧取众数），稳定输出

## 参考

- [rknn_model_zoo LPRNet](https://github.com/airockchip/rknn_model_zoo/tree/main/examples/LPRNet)
