"""Turn the raw light map from env_from_photo.py into an .hdr for render_studio.py: blur it (the car's surface is not
a perfect mirror, so single directions are noisy), and fill the half below the horizon with the studio floor.

  python3 kit/match/env_finish.py <map.npy> <out.hdr> [blur degrees=6] [floor brightness=0.03]
"""
import sys
import numpy as np, cv2
env = np.load(sys.argv[1]).astype(np.float32); out = sys.argv[2]
blur = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
floor = float(sys.argv[4]) if len(sys.argv) > 4 else 0.03
H, W = env.shape[:2]
lum = env.mean(2, keepdims=True); env = np.repeat(lum, 3, 2)          # the studio is neutral grey: drop colour noise
env = np.clip(env, 0, np.percentile(env, 99.5))
k = blur / 360 * W
env = cv2.GaussianBlur(env, (0, 0), k)
env[H // 2 + 2:] = floor
cv2.imwrite(out, env[..., ::-1].astype(np.float32))
print("wrote", out, "mean", round(float(env.mean()), 3), "max", round(float(env.max()), 3))
