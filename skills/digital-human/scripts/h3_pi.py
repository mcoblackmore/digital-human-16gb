"""Audio-driven talking video with MiniMax H3 FL2VA + pi-H3 few-step DWD adapters.

This is the pi-H3 twin of h3_lipsync.py. The audio is still ours: PixaromaH3AudioSync drops the
recording into the sound half of the AV latent and freezes it (noise_mask 0), so the sampler can
only change the picture. What changes is the base model and the sampling path:

  * base = minimax_h3_fl2va (first-frame to video+audio), NOT ref2va. pi-H3 1.0 adapter only
    supports FL2VA; there is no ref2va few-step adapter.
  * the portrait is the first frame (MiniMaxH3ImageToVideo stretches it to the canvas, like the
    refiner stage does today), so identity is anchored the same way per clip.
  * pi-H3 adapter + pi-Flow scheduler (max_raw_t 0.96 for 4 steps / 0.93 for 2) + DWD decode,
    which predicts pixels at the last step and skips the video VAE decoder.

usage: h3_pi.py <portrait.png> <voice.wav> <out_dir> [prompt] [width=1280] [height=800]

env:
  COMFY_URL (http://127.0.0.1:8189), H3_SEED (42), H3_LENGTH (192, 17n+5 at 24 fps)
  H3_CLIP   qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
  H3_AVAE   minimax_h3_audio_vae_fp32.safetensors
  H3_PI_UNET     minimax_h3_fl2va_pruned_int8_convrot.safetensors
  H3_PI_VAE      minimax_h3_video_vae_int8_convrot.safetensors
  H3_PI_STEPS    4 | 2 (picks the matching DWD adapter and max_raw_t)
  H3_PI_ADAPTER  override the adapter file for the chosen step count
  H3_PI_SPARK=1  MiniMax H3 Spark attention (SM89 build) instead of dense attention
  H3_PI_SAGE=1   KJNodes H3 SageAttention patch instead of dense attention (do not combine)
  H3_PI_SCOPE    Spark sparse_scope (target-video; joint-video only for reference video)
  H3_PI_TOPK     Spark topk_ratio (0.2)
  H3_PI_FIRST_FRAME  continue from this image instead of the portrait (seam chaining)
  H3_PI_LAST_FRAME   optional last-frame anchor
  H3_PI_NO_SYNC=1    skip AudioSync: FL2VA invents its own voice (A/B baseline only)
  H3_PI_NO_DWD=1     non-DWD adapter: decode the video with the VAE instead of DWD Decode
  H3_PI_DRY=1        print the API graph and exit without uploading or rendering

Measured on the 4060 Ti 16 GB (1280x800, 158 frames, seed 3, L03 6.24 s): 4-step dense 731 s,
4-step Sage 501 s, 2-step Sage 350 s but visibly softer (bottom-band sharpness 136 -> 81),
Spark 541 s. The 4-step path is at parity with the production 720p draft+refine (78 s/s), so this
is a preview tool until a ref2va adapter exists. See lab/05_pi_h3/README.md.
"""
import json, os, sys, time
import comfy

portrait, voice, out = sys.argv[1], sys.argv[2], sys.argv[3]
prompt = sys.argv[4] if len(sys.argv) > 4 else (
    'A person speaks directly to the camera in a warm study lined with bookshelves. '
    'He sits still with his hands out of frame, no gestures. '
    'Camera: locked-off tripod, static frame.')
W = int(sys.argv[5]) if len(sys.argv) > 5 else 1280
H = int(sys.argv[6]) if len(sys.argv) > 6 else 800

UNET = os.environ.get('H3_PI_UNET', 'minimax_h3_fl2va_pruned_int8_convrot.safetensors')
CLIP = os.environ.get('H3_CLIP', 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors')
VAE = os.environ.get('H3_PI_VAE', 'minimax_h3_video_vae_int8_convrot.safetensors')
AVAE = os.environ.get('H3_AVAE', 'minimax_h3_audio_vae_fp32.safetensors')
STEPS = int(os.environ.get('H3_PI_STEPS', '4'))
ADAPTER = os.environ.get('H3_PI_ADAPTER') or (
    'pi_h3_2step_dwd_adapter_int8_convrot.safetensors' if STEPS <= 2
    else 'pi_h3_4step_dwd_adapter_int8_convrot.safetensors')
LEN = int(os.environ.get('H3_LENGTH', '192'))
SEED = int(os.environ.get('H3_SEED', '42'))
MAXRAW = float(os.environ.get('H3_PI_MAXRAW', '0.93' if STEPS <= 2 else '0.96'))
MINT = float(os.environ.get('H3_PI_MINT', '0.0'))
FINAL_SCALE = float(os.environ.get('H3_PI_FINAL_SCALE', '0.6'))
SHIFT_V = float(os.environ.get('H3_PI_SHIFT_VIDEO', '12'))
SHIFT_A = float(os.environ.get('H3_PI_SHIFT_AUDIO', '3'))
SPARK = os.environ.get('H3_PI_SPARK', '0') == '1'
SAGE = os.environ.get('H3_PI_SAGE', '0') == '1'
TOPK = float(os.environ.get('H3_PI_TOPK', '0.2'))
SCOPE = os.environ.get('H3_PI_SCOPE', 'target-video')
NO_SYNC = os.environ.get('H3_PI_NO_SYNC', '0') == '1'
NO_DWD = os.environ.get('H3_PI_NO_DWD', '0') == '1'
FIRST_FRAME = os.environ.get('H3_PI_FIRST_FRAME')
LAST_FRAME = os.environ.get('H3_PI_LAST_FRAME')
DRY = os.environ.get('H3_PI_DRY', '0') == '1'


def upload(path):
    return path if DRY else comfy.upload(path)

if SPARK and SAGE:
    raise SystemExit('H3_PI_SPARK and H3_PI_SAGE are alternatives; enable one')
if STEPS not in (2, 4):
    raise SystemExit(f'H3_PI_STEPS must be 2 or 4, got {STEPS}')
if NO_DWD and 'dwd' in ADAPTER.lower():
    print('warning: H3_PI_NO_DWD=1 with a DWD adapter; '
          'use pi_h3_2step_adapter.safetensors / pi_h3_4step_adapter.safetensors instead', flush=True)

g = {
    "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
    "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "minimax", "device": "cpu"}},
    "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
    "avae": {"class_type": "VAELoader", "inputs": {"vae_name": AVAE}},
    "adapt": {"class_type": "Load LakonLab Adapter", "inputs": {
        "model": ["unet", 0], "adapter_name": ADAPTER, "adapter_strength": 1.0}},
    "shift": {"class_type": "MiniMaxH3SigmaShift", "inputs": {
        "model": ["adapt", 0], "shift_video": SHIFT_V, "shift_audio": SHIFT_A}},
    "img": {"class_type": "LoadImage", "inputs": {"image": upload(portrait)}},
    "aud": {"class_type": "LoadAudio", "inputs": {"audio": upload(voice)}},
}
model_src = ["shift", 0]

if SPARK:
    # Spark-H3 SM89: sparse_scope=target-video keeps the portrait/reference dense and compresses
    # only target-video attention, which is the Ref2VA-safe convention.
    g["spark"] = {"class_type": "MiniMaxH3SparkAttentionSM89", "inputs": {
        "model": model_src, "mode": "speed", "steps": STEPS,
        "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 4,
        "topk_mode": "topk_ratio", "topk_ratio": TOPK, "topk_blocks": 228,
        "dense_layers": 0, "min_tokens": 12288, "strict": True,
        "dense_backend": "inherit", "tail_granularity": "query",
        "reblock_layout": "q_reuse_k", "sparse_scope": SCOPE,
        "producer_chunk": 16384, "chunk_path": "none"}}
    model_src = ["spark", 0]
elif SAGE:
    # KJNodes H3 patch; must sit on the model wire before the sampler, same as h3_lipsync.py.
    g["sage"] = {"class_type": "MiniMaxH3MemoryEfficientSageAttentionPatch", "inputs": {"model": model_src}}
    model_src = ["sage", 0]

g["cond"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
    "clip": ["clip", 0], "vae": ["vae", 0], "prompt": prompt,
    "width": W, "height": H, "length": LEN, "first_frame": ["img", 0]}}
if FIRST_FRAME:
    g["first"] = {"class_type": "LoadImage", "inputs": {"image": upload(FIRST_FRAME)}}
    g["cond"]["inputs"]["first_frame"] = ["first", 0]
if LAST_FRAME:
    g["last"] = {"class_type": "LoadImage", "inputs": {"image": upload(LAST_FRAME)}}
    g["cond"]["inputs"]["last_frame"] = ["last", 0]

latent_src = ["cond", 1]
if NO_SYNC:
    guider_model = model_src
else:
    g["sync"] = {"class_type": "PixaromaH3AudioSync", "inputs": {
        "model": model_src, "latent": latent_src, "audio_vae": ["avae", 0], "track": ["aud", 0]}}
    guider_model, latent_src = ["sync", 0], ["sync", 1]

g["guider"] = {"class_type": "BasicGuider", "inputs": {
    "model": guider_model, "conditioning": ["cond", 0]}}
g["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}}
g["sampler"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
g["sigmas"] = {"class_type": "pi-Flow Scheduler", "inputs": {
    "model": model_src, "steps": STEPS, "min_raw_t": MINT,
    "max_raw_t": MAXRAW, "final_step_size_scale": FINAL_SCALE}}
g["sample"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
    "noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
    "sigmas": ["sigmas", 0], "latent_image": latent_src}}
g["audio"] = {"class_type": "VAEDecodeAudio", "inputs": {
    "samples": ["sample", 0], "vae": ["avae", 0]}}
if NO_DWD:
    g["dec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
else:
    g["dec"] = {"class_type": "DWD Decode", "inputs": {"samples": ["sample", 0]}}
g["video"] = {"class_type": "CreateVideo", "inputs": {
    "images": ["dec", 0], "fps": 24, "audio": ["audio", 0]}}
g["save"] = {"class_type": "SaveVideo", "inputs": {
    "video": ["video", 0], "filename_prefix": "h3_pi", "format": "mp4"}}

print(f'H3 pi FL2VA {W}x{H}, {LEN} frames, {STEPS} steps (max_raw_t {MAXRAW}), '
      f'adapter={ADAPTER}, spark={SPARK} sage={SAGE} sync={not NO_SYNC} dwd={not NO_DWD}',
      flush=True)
if DRY:
    print(json.dumps(g, indent=1, ensure_ascii=False))
    raise SystemExit(0)
t0 = time.time()
e = comfy.run(g, poll=10)
files = [f for f in comfy.download(e, out) if f.endswith('.mp4')]
comfy.free()
print(json.dumps({"status": e.get('status', {}).get('status_str'), "files": files,
                  "seconds": round(time.time() - t0), "error": comfy.error(e)}, ensure_ascii=False))
