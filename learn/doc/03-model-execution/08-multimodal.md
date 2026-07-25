# 多模态支持（Multimodal）

> 核心文件：`python/sglang/srt/multimodal/`、`python/sglang/srt/managers/multimodal_processor.py`

## 概述

SGLang 支持多种多模态输入——图像、视频和音频。多模态处理的本质是将非文本输入转换为**嵌入向量**，然后注入到文本 token 的嵌入序列中，使语言模型可以"理解"视觉/音频内容。

## 架构总览

```
多模态输入（图像/视频/音频）
    │
    ▼
multimodal_processor.py              ← 多模态处理管理器
    │
    ├── 图像处理（mm_utils.py）
    │   ├── 图像解码（PIL/OpenCV）
    │   ├── 缩放与填充（anyres / anyres_max）
    │   └── 视频帧提取
    │
    ├── 多模态处理器（processors/）
    │   ├── base_processor.py        ← BaseMultimodalProcessor
    │   ├── clip.py                  ← CLIP 图像编码
    │   ├── llava.py                 ← LLaVA 图像处理
    │   ├── qwen_vl.py               ← Qwen-VL 处理器
    │   ├── internvl.py              ← InternVL 处理器
    │   ├── gemma3.py / gemma4.py    ← Gemma 多模态
    │   ├── pixtral.py               ← Pixtral 处理器
    │   ├── phi4mm.py                ← Phi-4 多模态
    │   ├── mllama4.py               ← LLaMA 4 多模态
    │   └── whisper.py               ← Whisper 音频处理
    │
    └── Vision Transformer 加速
        ├── vit_cuda_graph_runner.py        ← VIT CUDA Graph
        └── internvl_vit_cuda_graph_runner.py ← InternVL VIT 加速
```

## 多模态处理流程

以图像输入为例：

```
1. 前端解析
   图像 URL/Base64 从请求消息中提取

2. 图像预处理（mm_utils.py）
   图像解码 → 缩放至模型支持的分辨率
   支持 anyres（任意分辨率）和 anyres_max 策略

3. 处理器前向（processors/）
   使用对应的视觉编码器（如 CLIP ViT）提取图像特征
   输出：图像嵌入向量序列

4. 嵌入注入
   图像嵌入按特定格式插入到文本嵌入序列中
   通常使用特殊的占位 token（如 <image>）

5. 模型前向（标准语言模型）
   模型处理包含图像嵌入的完整序列
   文本和图像信息在 Transformer 层中融合
```

## 处理器子模块（`processors/`）

每个模型系列有自己的多模态处理器：

| 处理器 | 对应模型 | 视觉编码器 | 特点 |
|--------|---------|-----------|------|
| `clip.py` | 通用 CLIP | CLIP ViT | 标准图像编码 |
| `llava.py` | LLaVA 系列 | CLIP / SigLip | 视觉指令微调 |
| `qwen_vl.py` | Qwen-VL / Qwen2-VL | 定制 ViT | 多分辨率支持 |
| `internvl.py` | InternVL 系列 | InternViT | 动态分辨率 |
| `gemma3.py` | Gemma 3 | SigLip | 高效编码 |
| `pixtral.py` | Pixtral | 定制 ViT | 多模态理解 |
| `whisper.py` | Whisper | 音频编码器 | 语音识别 |

所有处理器继承自 `BaseMultimodalProcessor`，定义标准接口。

## 视频处理

视频处理通过 `mm_utils.py` 中的帧提取功能实现：

1. 从视频文件中解码帧（均匀采样或关键帧提取）
2. 每帧独立通过图像处理器编码
3. 帧序列嵌入按时间顺序注入

音频支持包含在 `audio_from_video.py` 和 `whisper.py` 中。

## Vision Transformer 加速

视觉编码器（ViT）的前向传播通过 CUDA Graph 加速：

- `vit_cuda_graph_runner.py`：通用 VIT 的 CUDA Graph 封装
- `internvl_vit_cuda_graph_runner.py`：InternVL 特化的 VIT 加速

与语言模型类似，VIT 的 CUDA Graph 捕获在首次推理时完成，后续复用。

## 多模态编码器的位置

多模态处理分为两个阶段：

```
第一阶段：预处理（CPU 或 GPU）
   主线程：multimodal_processor_manager.py
      │
      ├── 图像解码（CPU：Pillow / OpenCV）
      ├── 缩放和填充（CPU / GPU）
      └── VIT 前向（GPU：可选 CUDA Graph）
      │
      ▼
   图像嵌入向量

第二阶段：注入到主模型
   模型 forward 时嵌入层接收 input_embeds 参数
   图像嵌入与文本嵌入拼接后输入 Transformer
```

## 学习产出

- 理解多模态处理的基本流程：预处理 → 编码 → 注入
- 了解 `BaseMultimodalProcessor` 的接口设计
- 了解不同模型系列（LLaVA、Qwen-VL、InternVL）的视觉编码差异
- 理解 VIT CUDA Graph 加速的实现方式
- 掌握图像嵌入如何注入到语言模型的主序列中
