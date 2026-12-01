---
name: digital-human
description: 用开源模型在本地做一个 AI 数字人主播：用文字写出脸（Qwen-Image-Edit-2511），用文字设计声音（Qwen3-TTS），再让它照着声音开口说话（InfiniteTalk + Wan2.1，跑在 ComfyUI 里）。每一步先量化检查，再拼对比图交给人挑。用户想做数字人、虚拟主播、AI 主持人，或者给已有的数字人换衣服、换背景、配新台词、做说话视频时使用。
---

# 数字人制作

这是 Builder² 做 AI 主播王渔鱼时实际走通的流程。你负责跑脚本、量结果、拼对比图；人负责说想要什么，再从对比图里挑。

脚本在 `scripts/`，ComfyUI 画布版的工作流在 `workflows/`（形象编辑、说话视频），模型清单和下载地址在 `reference/models.md`。

## 红线

- 脸和声音都从文字开始写。不拿任何真人的照片或录音当参考，名人、主播、朋友都不行。想参考谁的长相，只把特点写成文字：照片喂进去，模型会把那个人的脸一起搬过来。
- 发布时标明是 AI 生成：画面角上加标识，YouTube 选「更改或合成内容」，B 站勾「含 AI 生成内容」。
- 每一步出几个候选，拼成对比图交给人挑。人没挑之前，不往下走。
- **生成期间禁止休眠**。跑片前先 `powercfg /change standby-timeout-ac 0`（休眠、硬盘同样设 0），并在进程里用 `SetThreadExecutionState(ES_CONTINUOUS|ES_SYSTEM_REQUIRED|ES_DISPLAY_REQUIRED)` 持锁——策略只防"策略没被改"，执行态锁才防"空闲计时器把 15 分钟的精修打断"。`produce_hires.py` 启动时两件都做，并在预检里回读校验：AC 待机时间必须是 0，否则直接报错不开跑。

## 第 0 步：开工前检查

用户第一次提需求，先跑 `python scripts/check_setup.py`，把结果整理成一张清单回给用户。它会查 ComfyUI 连不连得上（默认 `http://127.0.0.1:8188`，别的电脑用环境变量 `COMFY_URL`），三个插件的节点在不在，11 个模型文件齐不齐，本机的 Python 包、CAM++ 和 ffmpeg。

缺什么，按 `reference/models.md` 告诉用户下哪个文件、放哪个文件夹。几个 G 的大文件，先说清大小，等用户同意再下。

## 第 1 步：脸

工具：`qwen_edit.py` 批量提交改图任务（Qwen-Image-Edit-2511，4 步提速 LoRA，每张约 35 秒），`face_check.py` 用 InsightFace 量脸，`contact_sheet.py` 拼对比图。

`qwen_edit.py` 的任务文件：

```json
[{"image": "blank:1248x832", "prompt": "...", "seed": 1, "name": "face_s1"},
 {"image": "start.png", "image2": "locked_face.png", "prompt": "...", "seed": 2, "name": "shirt_s2"}]
```

`image` 是要改的图，`blank:宽x高` 是一张灰底画布。`image2` 是第二张参考图，提示词里叫「图 2」。

1. **写五官。** 先跟用户问清楚年龄、性别、脸型、眉眼、发型、妆、表情、穿着和场景，写成一句一句的描述，比如：「更瘦的鹅蛋脸，下颌线清楚，眼神冷静专注，眉毛平直，淡妆，闭着嘴笑，二十八九岁」。起点可以是一张没有人的场景照片，也可以用灰底画布，提示词写「在画面中间加一位……」。同一句提示词换 4–6 个 seed。
2. **量和挑。** 每张跑 `face_check.py`，把数字标在对比图上（`contact_sheet.py out.jpg 3 512 a.png="sim 0.86" ...`），交给人挑。
3. **摆正头。** 编辑模型会照着原图的姿势画，提示词里不提，它不会顺手把头摆正。头歪超过 5 度，在下一次改图的提示词里写明「正对镜头，头摆正，不歪」，我们做王渔鱼时从 12 度降到了 3 度多。单独发一句「只把头摆正，其他不变」，我们试过几乎改不动。剩下 2–5 度，用 `level_head.py` 只转头部那一块。每一步做完都量一次。
4. **构图。** 跟它说「重新构图」，它只会把镜头往后拉，人越来越小。先用 `crop_face.py` 按脸的位置裁好，让脸占画面宽度两成左右，再把裁好的图整张重画一遍，提示词写清楚场景，要清晰的细节。
5. **加 logo 或道具。** 把 logo 图片当 `image2` 喂进去，提示词写「把图 2 的 logo 印在她的 T 恤胸前」。
6. **换头。** 身体那张图当 `image`，脸那张图当 `image2`，让它整张一次画出来。只换头、再回头修脖子，头会比原来小一圈，脖子怎么修都接不上。
7. **锁脸。** 人定下一张脸（下面叫定稿脸）以后，之后每次编辑都把定稿脸当 `image2` 一起喂进去，提示词里写「脸和图 2 保持一模一样」。出图后跑 `face_check.py --ref 定稿脸.png`，相似度低于 0.80 的换 seed 重来。日常换衣服、换背景，都走这一步。
8. **改成 16:9。** 不想动脸，就只补两边：`outpaint_169.py prep` 做出两边模糊的画布，让编辑模型把两边补成同一个场景，再 `outpaint_169.py merge` 把原图中间原样贴回去。提示词用英文，先说明两边只是模糊的占位，再写清左边、右边各接着画什么，比如：「This wide photo's left and right edges are only blurry placeholders. Extend the scene naturally into them: on the left, continue the bookshelf and the warm lamp glow; on the right, continue the bookshelf and the microphone boom arm running out of the frame. Keep the person and everything in the middle exactly the same.」只写「补全两边」的话，模型会原样留着那两条糊的。出 2–4 个 seed，按原尺寸看两边，挑接得最自然的。

## 第 2 步：声音

工具：`voice_design.py` 用文字造声音，`voice_knobs.py` 调三个旋钮，`voice_profile.py` 存成声音档案，`tts_lines.py` 配音，`tts_qc.py` 用 CAM++ 和 Whisper 质检。

1. **写声音。** 用文字描述一个人：年龄、性别、音色高低、语速、语气、场合。比如：「二十八九岁的华人女性，声音清澈，音色略低，知性沉稳又亲切，像在播客里和朋友聊天」。跑 `voice_design.py`，同一段描述出 4 个 seed，让人听了挑一个。
2. **调旋钮（人说「轻一点」「沉一点」时用）。** `voice_knobs.py` 改挑中的那段声音，三个旋钮是音高、共鸣和起伏。每个只动一点：音高、共鸣 3%–8%，起伏 10%–20%，出 3–4 档给人听。克隆的时候，模型会照着参考声音的音高和语调念，所以改参考就等于改声音。我们测过 13 位知识区女主播，音高从 163 到 254 赫兹，大多在 176–254 赫兹。男声我们没测过。
3. **混合（可选）。** 两个设计出来的声音可以按比例混：`voice_profile.py 参考.wav "参考念的原文" voice.pt --mix 另一个.wav --ratio 0.3`。
4. **存成档案。** 定下来的声音用 `voice_profile.py` 存成 `.pt`。声音设计模型每次出的人都不一样，之后每句都用这个档案让克隆模型念，声音才不会变。加 `--say "一句测试台词"` 先听三遍。
5. **配音。** 台词写成 `script.json`，格式见 `tts_lines.py` 开头。每句念 3–10 遍：`tts_lines.py script.json voice.pt tts/ 6`。
6. **质检。** `tts_qc.py script.json tts/ 参考.wav` 会自动挑，过关线见下面的检查标准。标了 `<-- check` 的句子，要给人听一下。
7. **多音字。** Whisper 听出来的字和稿子对不上，多半是多音字念错了，比如「角色」念成 jiǎo 色。在那句台词里加一个 `"tts"` 字段，换成同音字（角色→绝色，调 tiáo→条，长 zhǎng→涨），字幕仍然用 `"text"`。然后只重念这一句。

## 第 3 步：开口说话

两条路，按显存选：

- **16 GB 及以下显存 → 用 3A（MiniMax H3）**：小显存下 Wan 的 block swap 会把权重来回搬，GPU 空转，慢到不可用。
- **24 GB 以上显存 → 用 3B（Wan + InfiniteTalk）**：这是原始方案，底稿约束头动，最稳。

### 3A. MiniMax H3 ref2va + Pixaroma H3 Audio Sync（16 GB 显存实测可用）

工具：`h3_lipsync.py`（本仓库新增），插件 `ComfyUI-Pixaroma`，模型见 `reference/models.md`。

1. **一句话生成。** 不需要底稿视频：
   `H3_STEPS=4 H3_LORA=minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors H3_LENGTH=192 python h3_lipsync.py 定稿.png 配音.wav talk/ "英文提示词" 1056 608`
   `H3_LENGTH` 是帧数（24 fps，17 的倍数 + 5，192 = 8 秒）。
2. **音频必须走 `PixaromaH3AudioSync`。** 塞进 `MiniMaxH3ReferenceToVideo` 的 `ref_audios` 只会影响音色，模型会自己编语音和时序（实测嘴型与配音相关性 0.04）。AudioSync 才把音频锁进渲染。
3. **它说的是克隆音色，不是原录音。** 内容与台词一致、音色接近参考音频，但波形不同（实测相关 0.04、频谱重合 0.76）。要原录音逐字一致，只能走 3B。
4. **分辨率上限。** 16 GB 卡：864×480（241 秒/8 秒）、1056×608（471 秒）可跑；**1280×736 直接渲染会把 ComfyUI 打崩**（进程级 OOM），1056→1280 的 latent 放大也会崩。
5. **嘴动幅度。** 比 Wan 版小。提示词里写 `clear, pronounced lip movements: his mouth opens wide and closes fully on every syllable` 能加大一些。
6. **镜头会自己动。** H3 生成的画面里镜头会轻微漂移/呼吸。提示词写 `locked-off tripod, completely static frame, no pan, no zoom, no dolly` 能减弱到可接受的程度（实测中心抖动 11 px 左右，观感可接受）。
   **不要用整帧变换去"修"**：`face_lock.py` 试过两种模式（等比缩放锁定、只平移锁定），都会因为 H3 本身的镜头前后微动而被放大成明显的呼吸式推拉，比原片更假。实测结论：保持原始输出。
   真要完全静止，得用 24 GB 以上显存走 Wan + InfiniteTalk 的底稿路线（3B），底稿本身是静止的。
7. **要更高分辨率：走 Deno 的「8plus2」两段式**（见 3A-2），不要用 SeedVR2 或纯 latent 放大——前者嘴部飘，后者眼睛会糊。
8. **ComfyUI 启动参数**（缺一不可）：`--disable-cuda-malloc --disable-dynamic-vram --disable-nvml-pressure --disable-pinned-memory`。32 GB 内存还要把页面文件设到 32–64 GB，否则报 `os error 1455`。

### 3A-2. 高分辨率两段式（Deno「8plus2」，16 GB 实测 1600×928）

草稿用小尺寸快速出片，满意后再花 2 步把 latent 放大并重绘细节。**比直接渲染高分省一半显存，比后置超分更保脸。**

1. **草稿**（896×512 / 124 帧 / 8 步，双 LoRA），同时保存 AV latent：
   ```
   H3_UNET=MiniMax-H3_DenoMix_ref2va_pruned_int8_v3.safetensors
   H3_STEPS=8
   H3_LORA=h3\MiniMax-H3-Ref2VA-Acc-8Step_pruned_comfy.safetensors;h3\minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors
   H3_LENGTH=124
   H3_SAVE_LATENT=deno_L01
   python h3_lipsync.py 定稿.png 配音.wav draft/ "英文提示词" 896 512
   ```
   实测 **330 秒**（未开 Sage；开 Sage 后约 −22%）。`H3_SAVE_LATENT` 会把 H3 的 AV latent 拆成 `*_video` / `*_audio` 两个 `.latent` 存到 ComfyUI/output（直接存整个 AV latent 会报 `'NestedTensor' object has no attribute 'contiguous'`）。
2. **精修**（1.8× latent + 2 步 + 音频屏蔽）：
   ```
   H3_UNET=MiniMax-H3_DenoMix_ref2va_pruned_int8_v3.safetensors
   H3_REFINER=minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors
   python refine_deno.py <draft>_video_*.latent <draft>_audio_*.latent 定稿.png 配音.wav refined/ 1600 928
   ```
   实测 **531 秒**（未开 Sage；开 Sage 后约 −32%），峰值显存 12 GB。成片 1600×928，眼睛正常。
3. **三个必须对齐的细节**（少一个就失败）：
   - **精修只跑 2 步**：`BasicScheduler(simple, 8, 1)` → `SplitSigmas(step=6)` → 取**输出槽 1**（低噪声段）。取槽 0 是从头重画，出来是纯噪声。
   - **音频 latent 用 `SolidMask(0)` + `SetLatentNoiseMask` 屏蔽**，只让画面参与重采样；不屏蔽会把音频也重画，还会多占显存。
   - **草稿必须是 896×512 / 124 帧**。1056×608 / 192 帧的草稿做 3 步全量精修会直接把 ComfyUI 打崩（注意力开销约 2.4 倍）。
4. **更省时间的替代**：只做第 1 步（896×512 草稿 330 秒），分辨率够用就别精修。
5. **最终放大到 1080p+**：视频作者的免费方案是 RTX VSR（`DenoRTXVFXVideoFinisher`，不到 1 分钟）；付费方案约 6 分钟。都不如上面的 latent 精修保脸。

### 3A-2c. pi-H3 直出（FL2VA + AudioSync，实验分支 `feat/pi-h3-fl2va-direct`）

pi-H3 1.0 的 2/4 步蒸馏适配器**只支持 FL2VA**，没有 ref2va。所以这不是给现有草稿挂一个 LoRA，而是换基座：首帧=定稿脸，音频仍由 `PixaromaH3AudioSync` 冻结，pi-Flow 调度 4 步 + DWD 一次出片，草稿/精修两段全部消失。

```
FL2VA + pi-H3 4 步 + DWD，1280×800 直出（~8 s / 192 帧）
  → join_clips 裁底部 10%（JC_CROP=0.10）→ 1280×720
```

- **实测结论（4060 Ti 16 GB，2026-12-01）**：4 步 Sage 501 s / 6.58 s（76 s/成片秒，与现有 720p 的 78 持平）；2 步 Sage 350 s（1.47×）但底部锐度 136→81，只能预览；Spark 541 s 不如 Sage；缓存复用会 access violation，必须保留 `--cache-none --disable-smart-memory`。完整数据和复现见 `lab/05_pi_h3/README.md`。
- **当前定位**：预览/分镜工具，正式交付继续走 ref2va 两段式；等 pi-H3 出 ref2va 适配器再评估替换。
- **闸门（本次已过）**：口型相关 ≥0.15（实测 0.36）、身份 sim ≥0.75（实测 0.82）、音轨一致（0.999）。
- **模型（约 28 GB 新增）**：见 `reference/models.md` 的 pi-H3 表；`ComfyUI-piFlow` 必须有，`ComfyUI-Spark-H3` 可选。
- **画布工作流**：`workflows/pi-H3 直出（Spark SM89）.json` 和 `workflows/pi-H3 直出（内置 Sol）.json`，来自官方仓库（和视频作者用的是同一套 piFlow + DWD 链路，不需要 Patreon 那份）。官方画布是“模型自己生成声音”，要配音驱动，需把 `PixaromaH3AudioSync` 插在 `MiniMaxH3ImageToVideo` 的 LATENT 与采样器之间，并把 AudioSync 的 model 输出接到 guider。
- **入口**：`produce_pi.py`（固定 `HIRES_ENGINE=pi`、render 1280×800、crop 0.10、TEMPO 1.2）。
- **单段试跑**（先量口型和身份，别直接跑整片）：

```bat
set H3_PI_STEPS=4
python scripts\h3_pi.py 定稿脸.png 配音.wav pi_out "英文提示词" 1280 800
:: 整片
python scripts\produce_pi.py episode.json voice.pt work_pi 1280 800
```

- **2 步预览**：`H3_PI_STEPS=2`（适配器自动切 2 步、`max_raw_t=0.93`），用于挑动作/机位；质量不够再 4 步定稿。
- **注意力**：`H3_PI_SPARK=1`（SM89 包，`sparse_scope=target-video`）或 `H3_PI_SAGE=1`，二选一；都不开是 dense 基线。
- **限制**：不支持 `HIRES_CHAIN=ref1s|video`（FL2VA 没有参考视频输入），只支持 `off|frame`；DWD 适配器必须配 `DWD Decode`，非 DWD 适配器设 `H3_PI_NO_DWD=1`。
- **DWD 与 AudioSync 的接口风险**：若 `DWD Decode` 报 `No DWD pixels for this latent`，先用 `H3_PI_NO_SYNC=1` 对照，确认是音频冻结导致；仍报就换非 DWD 适配器（`pi_h3_4step_adapter.safetensors`）+ `H3_PI_NO_DWD=1`。
- **未验证点**：官方没在 FL2VA 上验证过 AudioSync。若口型相关 <0.15，这条路只保留 2 步预览，说话仍走 3A。
- **环境要求（实测 4060 Ti 16 GB / 32 GB）**：ComfyUI **≥ 0.45**（本机 0.47.0），`ComfyUI-piFlow`，`av >= 17.1`；VHS 不再需要（`h3_pi.py` 用核心 `CreateVideo` + `SaveVideo`）。16 GB 卡启动必须加 `--cache-none --disable-smart-memory --disable-async-offload`，否则文本编码器 13.5 GB 不释放，加载 21 GB UNet 时报 `Windows fatal exception: access violation`。
- **隔离 lab（本机）**：`D:\hf_pi_lab`（ComfyUI 0.47 + 独立 python 副本，端口 8190），生产模型通过 `extra_model_paths.yaml` 只读挂载；新模型只放 lab 的 `models/loras`、`models/vae`。

### 3A-3. SageAttention：每个环节省 22–32%（16 GB / sm89 实测）

H3 的注意力是整条链路最重的开销。装上 SageAttention 后**画质不变、时间直接降**，而且和别的优化正交，可以叠加。

| 环节 | 不开 | 开 Sage | 提升 | 锐度 |
|---|---|---|---|---|
| 草稿 8 步 158 帧 | 421 s | **330 s** | −22% | 279.1 → 268.6 |
| 精修 2 步 1600×928 | 721 s | **491 s** | **−32%** | 160.0 → 161.2 |
| 每段合计 | 1142 s | **821 s** | **−28%** | 无实质变化 |

精修提升更大，因为它是纯大分辨率采样、注意力占比高；草稿有文本编码和 VAE 解码的固定开销摊薄了比例。

**接入方式**（两个脚本都支持 `H3_SAGE=1`）：

```python
g["sage"] = {"class_type": "MiniMaxH3MemoryEfficientSageAttentionPatch", "inputs": {"model": src}}
```

节点是 KJNodes 的 **`MiniMaxH3MemoryEfficientSageAttentionPatch`**（H3 专用，不是通用的 `PathchSageAttentionKJ`）。必须插在 **LoRA 之后、采样器之前**——采样器拿到的才是打过补丁的模型。`produce_hires.py` 默认 `HIRES_SAGE=1`。

**编译（Windows + ComfyUI 便携版，实测可行）**

官方 `build_wheel.bat` 会卡在依赖检查：torch 声明 `setuptools<82`，而 ComfyUI 自带 84.2.1。**不要去降级 setuptools**，直接用官方跳过参数：

```bat
call "...\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=8.9
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1
%PY% -m build --wheel --no-isolation --skip-dependency-check
%PY% -m pip install --force-reinstall --no-deps dist\sageattention-*.whl
```

`%PY%` 必须是 ComfyUI 的 `python_embeded\python.exe`——ABI 必须和运行时完全一致。源码用 [sjh00/SageAttention_Windows](https://github.com/sjh00/SageAttention_Windows)（Windows 原生，不需要 WSL，sm89 走 CUDA 路径不需要 Triton）。

**Sol-Attn 不要指望**：视频里常和 Sage 一起出现的 `ComfyUI-Sol-H3` 明确要求 **SM120/SM121 + Linux/WSL2**，在 Windows 上会静默降级成普通注意力，装了等于没装。sm89 的卡（4090、4060 Ti）用不了。

### 3B. Wan + InfiniteTalk（24 GB 以上显存）

工具：`still_source.py` 做底稿（不用模型），`infinitetalk_run.py` 提交 InfiniteTalk。

1. **底稿。** 把定稿图做成一段轻轻晃动、闭着嘴、没有声音的视频，长度是这句台词的时长加 0.5 秒：`still_source.py 定稿.png breathing_L01.mp4 6.8`
2. **生成。** `IT_PROMPT="用一句英文描述人物和场景" infinitetalk_run.py breathing_L01.mp4 tts/best/L01.wav talk/`。InfiniteTalk 一共画 4 步，先给底稿加一点噪声，再从第 2 步开始重画（`IT_START=2`），所以脸和动作都照着底稿，它只管把嘴加上去。默认 896×512，seed 2。在 DGX Spark 上，5 秒的一句话约 5 分钟（含加载模型），13 秒的一句话要 8–10 分钟。成片是 `talk_<台词名>_00001-audio.mp4`。
3. **不用底稿的情况。** 第一个参数写 `-`，再加 `IT_REF=定稿.png`，模型会直接拿照片生成。这样头动得多，大约是用底稿时的两倍，只在人想要更多动作时用。
4. **嘴和声音对齐。** 嘴会比声音早一点。把声音往后挪，中文 0.12 秒，英文 0.16 秒；画面最后一帧多停同样长，免得切掉最后一个字：

   ```
   ffmpeg -i talk.mp4 -filter_complex "[0:v]tpad=stop_mode=clone:stop_duration=0.12[v];[0:a]adelay=120|120[a]" -map "[v]" -map "[a]" -c:v libx264 -crf 17 -pix_fmt yuv420p -c:a aac -b:a 192k L01.mp4
   ```

   电脑上没有 `ffmpeg` 命令的话，用 imageio-ffmpeg 自带的那个：`python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"` 会打出它的路径。

5. **检查。** 抽开头、中间、结尾三帧，跑 `face_check.py --ref 定稿.png`，低于 0.80 的换个 seed 重跑。嘴型给人看一遍。
6. **显存不够。** 我们在 Spark 上量到，896×512 生成时显存峰值约 24 GB。所以 24 G 显存的显卡要在 WanVideoWrapper 里给模型加载节点接一个 block swap 节点，或者换更小的压缩模型，会更慢。**16 GB 卡上即使 swap 30–40 层也会 OOM 或 GPU 空转**，直接走 3A。


## 实测选型（16 GB 显存，RTX 4060 Ti / 32 GB 内存）

同一句 7.4 秒的配音，两条路都跑通过，各有取舍：

| 路线 | 分辨率 | 耗时 | 嘴型 | 镜头 | 声音 |
|---|---|---|---|---|---|
| **Wan + InfiniteTalk**（3B） | 896×512 | 981 秒 | 跟配音 | 底稿约束，最稳 | **就是原录音** |
| **MiniMax H3**（3A） | 1056×608 | 460 秒 | 跟配音 | 会轻微漂移（提示词可减弱） | 克隆音色，非原录音 |

选择建议：

- **要 2 倍速度、要更高分辨率、能接受音色克隆** → 3A（H3，1056×608）
- **要原录音逐字一致、要镜头完全静止** → 3B（Wan，896×512）
- 两条都别超：Wan 上 896×512 是上限；H3 上 1056×608 是上限（1152×640 起必崩）

**整段长片不要指望一次跑完**：H3 单段超过 ~192 帧（8 秒）会崩 ComfyUI；Wan 的 198 帧也要开 VAE 分块。10 句台词 = 10 次渲染，16 GB 卡上合计 1 小时以上，先跟人确认值不值得。

## 长视频：分段生成 + 一键拼接

H3 单段上限约 192 帧（8 秒），再长会崩。1 分钟片子 = 12 段，拼起来需要处理三件事，`join_clips.py` 一次做完。

```
python join_clips.py 成片.mp4 段1.mp4 段2.mp4 ...
```

它按顺序做三件事，每一步都是实测出来的：

1. **裁掉底部 12%**：H3 会在胸像构图的下缘凭空生成手指/手，提示词写 `hands out of frame, no fingers` **压不住**（实测仍然出现）。裁剪是唯一可靠的办法。
2. **对齐到最大的脸（只放不缩）**：把所有段统一放大到「最大的那张脸」并居中到第一段的脸位置。**不能缩小**——缩小会让画面比画布小，画布外的边必须填充，`BORDER_REPLICATE` 会拉出竖条残影、`BORDER_REFLECT` 会露出镜像复制，两种都很难看。放大上限 1.35×，轻微发软但干净。
3. **按语音边界裁剪（不是固定裁头）**：每段开头有一记爆音（实测前 100 ms 峰值 863–931，正常语音只有 145–507），它会被静音检测误判成"第一个字"，把真正的语音起点藏起来——结果段落间留下约 0.5 秒空档。脚本先跳过开头 0.15 秒再找首尾语音边界，实测把拼接处停顿从 0.48 秒压到 0.12 秒（自然换气长度）。

| 检查项 | 拼接前 | 拼接后 |
|---|---|---|
| 人脸尺寸跳变 | −29.1% | **+0.9%** |
| 人脸位移 | −37 px | **−1.1 px** |
| 段首爆音峰值 | 863 | **34** |

**注意**：对齐到「最小的脸」意味着人物整体会退后一点（画面更宽）。想完全避免，得让每段一开始就同构图——用 Deno 的 `CSGlideCastCS` 的 `first_frame`（他的 H3 Studio 工作流自带），但要走 GUI 工程。

### 接缝跳动：先量，再治

实测 10 段拼接片（892 帧）：普通帧间差 **0.43**，切点处 **10.4–22.2**（31–52 倍）。切点亮度差只有 ±1.5，前后帧结构相关 0.64–0.92——**是姿态/几何错位，不是调色问题**。所以调色、加锐都没用。

两段接缝的对照实验（普通帧差中位数 0.43）：

| 方案 | 切点跳变 | 代价 |
|---|---|---|
| 什么都不做 | 13.54 | — |
| 末帧作第二参考图（`H3_FIRST_FRAME`） | 12.10（−11%） | 无 |
| **上一段整段作参考视频（`H3_REF_VIDEO`）** | **7.85（−42%）** | **渲染 862 秒 vs 360 秒，2.4 倍** |
| 6 帧融合（`JC_XFADE=6`） | 3.84（−72%） | 拼接多几秒 |
| **参考视频 + 融合** | **2.29（−83%）** | 上面两项相加 |

结论：**融合是主力，生成端的续接只是辅助**。`H3_FIRST_FRAME` 效果有限，因为那个节点没有真正的 first_frame 输入，只是多挂一张参考图；`H3_REF_VIDEO` 才有实质效果，但要多花 2.4 倍时间。编排器里 `HIRES_CHAIN=video|frame|off` 三档可选，默认 `video`。

| 手段 | 做法 | 备注 |
|---|---|---|
| 切点融合 | `JC_XFADE=6`：从每段**第一个保留帧**起 6 帧，与上一段末帧加权溶解 | 必开，收益最大 |
| 参考视频续接 | 上一段整段作为 `H3_REF_VIDEO` | 2.4 倍时间换 42% |
| 减少接缝 | 按段落生成（3–4 段）而不是按句（10 段） | 接缝数少一半以上 |

**坑**：融合必须从「裁切后的第一帧」开始。拼接会先裁掉段首 0.3–0.56 秒静音，融合第 0 帧等于把效果扔了——实测数字一模一样（22.17 → 22.17），看起来像「融合没用」。

融合不改帧数、不碰音频，所以不会破坏口型同步（实测视频 37.083s / 音频 37.084s）。

## 全自动跑：六条硬规则

一条 37 秒的片子，实际渲染只用了 **1 小时 51 分**，从开跑到出片却隔了 **12 小时**。差额全是工程问题：

| 浪费 | 代价 |
|---|---|
| 拼接步骤失败但只打印 stdout，没查退出码 | **10.5 小时**空转 |
| refiner LoRA 路径写成 `h3\...`，实际在 `loras\` 根目录 | 6 段精修全废，返工 1 小时 |
| 重跑产生新文件名，清单按连号推断 | L01 拼两遍、L02 整段丢失 |
| 看门狗用 `taskkill /im python.exe` 重启 | 把驱动进程自己杀了 |
| ComfyUI 崩了但端口还在监听 | 探测「活着」，提交才超时 |

`produce_hires.py` 已实现六条：

1. **每个子进程查 `returncode` + `stderr`**，非零就抛错。只打印 stdout 等于没检查。
2. **每个阶段验证产物**：文件存在 + `ffprobe` 读得出时长 + 有视频流。拼接后核对总时长（对比 `EXPECTED`，允许 1 秒误差）。
3. **看门狗盯最终产物**，不是盯进程存活。连续 3 次失败写 `STOP.txt` 停手，不无限重启。
4. **长任务前预检**：模型、LoRA、肖像、声纹、`ffprobe`、ComfyUI 全先验一遍。8 小时的任务不该死在拼写错误上。
5. **清单用「台词 id + 文本哈希」作键**，值存绝对路径。绝不用输出文件名顺序推断台词顺序。
6. **一个 supervisor 管完 draft→refine→join**，不留手动阶段边界。

ComfyUI 在这台机器上的固有行为：跑完一次重精修就可能崩，而且**崩了以后端口还在监听**（存活探测会误判）。所以每段精修前**无条件重启**——只杀 `python_embeded`（`taskkill /im python.exe` 会把驱动自己杀掉），约 25 秒，比「探测失败才重启」可靠。

## 单段残影：质检 + 重试（H3 是概率模型）

H3 同一提示词、同一参考图，换一个 seed 就可能出残影（底部或边缘被拉伸）或凭空生成手势。**提示词压不住，只能生成后检测**。

```
python qc_clips.py 段1.mp4 段2.mp4 ...        # 有坏段时退出码为 1
```

判定依据（都在底部 25% 区域上算）：

| 信号 | 阈值 | 含义 |
|---|---|---|
| 底部锐度中位数 | **< 150** | 残影/拉伸会让这块糊掉。干净段实测 170–370，坏段 51–65 |
| 段内锐度跌幅 | < 0.45 | 某些帧突然糊 |
| 帧间跳变 | > 12 | 手势或拉扯造成的突变 |

发现坏段就**换 seed 重生成**（`H3_SEED` 改一个值），最多两次；两次都坏就改提示词（加 `hands stay out of frame, no gestures`）。

**最稳但最贵**：每段生成两个候选（不同 seed），用 `qc_clips.py` 打分取好的那个——时间翻倍，几乎不会出坏段。

## 检查标准

| 检查什么 | 用什么 | 过关线 | 说明 |
|---|---|---|---|
| 图里有几张脸 | `face_check.py` | 正好 1 张 | 多了说明编辑时贴进了第二个人 |
| 头歪不歪 | `face_check.py` 的 eye_line_deg | 2 度以内 | 2–5 度用 `level_head.py`，超过 5 度先在改图提示词里写明正对镜头 |
| 和定稿脸像不像 | `face_check.py --ref` | 0.80 以上 | 我们的经验线；同一张脸改衣服，一般在 0.85 上下 |
| 脸占画面多宽 | `face_check.py` 的 face_w | 近景 0.18–0.25 | 播客式近景 |
| 是不是同一个声音 | `tts_qc.py`，CAM++ | 0.6 以上 | 同一个声音 0.73–0.88，串成别人的只有 0.31–0.44。「嗨」开头的短句最容易串 |
| 念错字没有 | `tts_qc.py`，Whisper | 错字率 0.05 以下 | 超过就要听，多半是多音字 |
| 语速 | `tts_qc.py` | 中文每秒 5 字左右 | 挑最接近的那遍 |
| 嘴和声音 | ffmpeg | 声音后挪：中文 0.12 秒，英文 0.16 秒 | |

## 跟人怎么配合

- 每一步做完，拼一张带编号和检查数字的对比图，问人选哪个。声音直接给文件让人听。
- 人的话通常只有一句，比如「头歪了」「声音轻一点」「这个头动得太多了」。把它拆成具体任务：先量，再决定改哪一步，改完再量一遍。改前改后的数字都告诉人。
- 人说某张「挺自然」，就别在它上面再叠修复。
- 新的大模型、新的插件，先问人再下载、再安装。
