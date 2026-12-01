"""720p episode supervisor on the FL2VA + pi-H3 DWD path (experimental branch).

What differs from produce_720p.py:
  * base model is minimax_h3_fl2va; pi-H3 4-step adapter replaces the 8-step draft + 2-step refiner
  * one render per line at the delivery geometry (1280x800 -> crop 10% -> 1280x720)
  * no draft latents, no refiner, no HIRES_REUSE; the manifest is still keyed by line+text hash

The audio path is unchanged: TTS -> atempo -> PixaromaH3AudioSync freezes the recording into the
AV latent. Measured on 2026-12-01 (4060 Ti 16 GB, 1280x800 / 158 frames): 4-step Sage 501 s at
76 s per output second, i.e. parity with the production draft+refine; 2-step Sage 350 s but soft.
Use this as a preview/blocking path, not as a faster final-delivery path, until a ref2va adapter
exists. Details: lab/05_pi_h3/README.md.

usage: produce_pi.py <episode.json> <voice.pt> <workdir> [render_w=1280] [render_h=800]
env (overridable): H3_PI_STEPS=4  H3_PI_SPARK=0  H3_PI_SAGE=1  JC_CROP=0.10
                   HIRES_TEMPO=1.2  HIRES_SNAP=auto  HIRES_QC_RETRY=0
                   PPI_PRINT_ONLY=1  (resolve and print the configuration, render nothing)
"""
import os
import subprocess
import sys

DEFAULTS = {
    'HIRES_ENGINE': 'pi',
    'JC_CROP': '0.10',
    'HIRES_TEMPO': '1.2',
    'HIRES_SNAP': 'auto',
    'HIRES_CHAIN': 'off',
    'HIRES_SAGE': '0',
    'HIRES_CLEAN': '1',
    'H3_PI_STEPS': '4',
    'H3_PI_SAGE': '1',
}

here = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    for key, value in DEFAULTS.items():
        os.environ.setdefault(key, value)
    # the wrapper's whole point is this engine; an inherited HIRES_ENGINE must not silently
    # turn 1280x800 into a ref2va draft size
    os.environ['HIRES_ENGINE'] = 'pi'

    w = int(sys.argv[4]) if len(sys.argv) > 4 else 1280
    h = int(sys.argv[5]) if len(sys.argv) > 5 else 800
    crop = float(os.environ['JC_CROP'])
    if w % 32 or h % 32:
        print('render size must be multiples of 32, got %dx%d' % (w, h))
        return 2
    if not 0.0 <= crop < 0.5:
        print('JC_CROP must be a fraction of the frame height, got %r' % crop)
        return 2
    out_h = int(round(h * (1.0 - crop)))
    if out_h % 2:
        print('delivery height %d is odd; ffmpeg/libx264 needs an even height' % out_h)
        return 2

    print('pi plan: FL2VA %s, %s steps, render %dx%d -> crop %.0f%% bottom -> deliver %dx%d, '
          'voice %sx' % (os.environ.get('H3_PI_UNET', '(h3_pi.py default)'),
                         os.environ['H3_PI_STEPS'], w, h, crop * 100, w, out_h,
                         os.environ['HIRES_TEMPO']), flush=True)
    for key in ('H3_PI_ADAPTER', 'H3_PI_SPARK', 'H3_PI_SAGE', 'H3_PI_SCOPE', 'HIRES_CHAIN',
                'HIRES_QC_RETRY', 'COMFY_URL'):
        print('  %s=%s' % (key, os.environ.get(key, '(default)')), flush=True)

    if os.environ.get('PPI_PRINT_ONLY') == '1':
        print('print-only: nothing rendered')
        return 0

    cmd = [sys.executable, os.path.join(here, 'produce_hires.py')] + sys.argv[1:4] + [str(w), str(h)]
    print('exec: %s' % ' '.join(cmd), flush=True)
    return subprocess.run(cmd, env=os.environ).returncode


if __name__ == '__main__':
    sys.exit(main())
