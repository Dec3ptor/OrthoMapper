# Dev helper: decode JPEGs to RGBA raw files at a given long side, for Node-side render tests.
import sys, os
from PIL import Image
src, dst, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(dst, exist_ok=True)
for f in sorted(os.listdir(src)):
    if not f.lower().endswith(('.jpg', '.jpeg')): continue
    im = Image.open(os.path.join(src, f)).convert('RGBA')
    w, h = im.size
    s = size / max(w, h)
    g = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    with open(os.path.join(dst, f + '.rgba'), 'wb') as fh: fh.write(g.tobytes())
    with open(os.path.join(dst, f + '.dim'), 'w') as fh: fh.write(f"{g.size[0]} {g.size[1]}")
print('ok')
