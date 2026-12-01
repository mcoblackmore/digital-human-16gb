# 05 pi-H3 直出（FL2VA + AudioSync）实测

> 机器：RTX 4060 Ti 16 GB / 32 GB RAM / Windows 11 / ComfyUI 0.47.0（隔离 lab `D:\hf_pi_lab`，端口 8190）
> 日期：2026-12-01 · 分支 `feat/pi-h3-fl2va-direct`

## 结论先说

**能用，但不是提速方案。** 4 步 Sage 的质量/口型/身份都过闸门，耗时与现有 720p 两段式基本持平（76 vs 78 s/成片秒）；2 步快 1.47×，但画面明显变软。当前只建议做**预览/分镜工具**，正式交付继续走 ref2va 两段式，等 pi-H3 出 ref2va 适配器再说。

## 测试条件

- 配音：`E:\Digital_human_demo\episode_hires\tts\L03_t1.wav`（6.24 s，1.0×，未 atempo）
- 帧数：158（17×9+5，6.58 s）
- 分辨率：1280×800（交付裁 10% → 1280×720）
- 形象：`ref\locked_face_169.png`；seed 3
- 提示词：固定机位、手不入画、清晰口型
- 指标：`lip_qc.py`（音频包络相关、嘴部运动 vs 包络相关、InsightFace 身份 sim、底部带 Laplacian）

## 结果

| 配置 | 耗时 | s/成片秒 | 口型相关 | 身份 sim 均值/最低 | 底部锐度 |
|---|---:|---:|---:|---:|---:|
| 4 步 dense | 731 s | 111 | 0.339 | 0.815 / 0.740 | 129.6 |
| **4 步 Sage** | **501 s** | **76** | **0.357** | **0.820 / 0.779** | **136.2** |
| 4 步 Sage + 缓存 | 481 s | 73 | — | — | — |
| **2 步 Sage** | **350 s** | **53** | **0.439** | 0.795 / 0.751 | **81.0** |
| 4 步 Spark（speed, topk 0.2） | 541 s | 82 | 0.286 | 0.815 / 0.762 | 125.0 |

对照（生产 720p 两段式，5.17 s 成片）：404 s = 78 s/成片秒，口型相关 0.188，锐度 229.5。

## 判断

1. **AudioSync 在 FL2VA 上成立**：输出音轨与输入包络相关 0.999，口型相关 0.36–0.44，明显高于生产 0.188；身份 sim 0.82 与生产同级。原来的最大不确定点已排除。
2. **速度没有代差**：pi-H3 的收益来自 20 步→4 步，而现有生产线已经是 4 步 turbo LoRA；4 步下两边都是 ~76–78 s/成片秒。
3. **2 步是唯一明显的提速**（1.47×），但底部锐度 136→81，帧检查能看出头发/皮肤细节掉档；只适合预览。
4. **Spark 不如 Sage**（541 vs 501 s，口型 0.286 vs 0.357），Windows/SM89 + ComfyUI 0.47 下没有体现宣传的加速比。
5. **缓存不可用**：关掉 `--cache-none --disable-smart-memory` 后，同一进程第二次加载 21 GB UNet 会 `Windows fatal exception: access violation`（32 GB 内存 + 32 GB 页面文件）。稳定配置必须保留这两个参数，代价是每段重载模型（约 20–50 s）。
6. **DWD 与 AudioSync 兼容**：没有出现 `No DWD pixels for this latent`，音频冻结不影响 DWD 像素头。

## 复现

```bat
:: lab 启动（稳定内存配置）
D:\hf_pi_lab\start_pi_lab.cmd
:: 4 步 Sage
set "H3_PI_STEPS=4" & set "H3_PI_SAGE=1"
python scripts\h3_pi.py 定稿脸.png L03_t1.wav out "prompt" 1280 800
:: 2 步预览
set "H3_PI_STEPS=2"
python scripts\h3_pi.py 定稿脸.png L03_t1.wav out "prompt" 1280 800
```

模型与校验：FL2VA 基座复用生产文件（SHA256 与 HF 一致）；新增 `pi_h3_4step/2step_dwd_adapter_int8_convrot`（各 2.19 GB）、`minimax_h3_video_vae_int8_convrot`（2.81 GB）、`pi_h3_4step_adapter`（0.50 GB 回退），均已核对 SHA256。

## 样片

`C:\Users\shi\Desktop\pih3_test\`：`dense_1280x800.mp4`、`sage_1280x800.mp4`、`sage_cached_1280x800.mp4`、`2step_1280x800.mp4`、`spark_1280x800.mp4`、`smoke_640x384.mp4`。
