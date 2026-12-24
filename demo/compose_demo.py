import os, json
from PIL import Image, ImageDraw, ImageFont
D = 'demo'
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(p, s): return ImageFont.truetype(p, s)
def load(p): return Image.open(os.path.join(D, p)).convert('RGB')

# ---------- cleanup_plant.png: full before/after + 3x zoom insets of the changed spot ----------
b, a = load('work/cleanup_before.png'), load('work/cleanup_after.png')
W, H = b.size; gap = 10; top = 50; crop = (215, 215, 345, 540)  # left side of the plant, where floater clusters sit
zb = b.crop(crop); zw, zh = zb.size; k = 2
zb = zb.resize((zw*k, zh*k), Image.LANCZOS); za = a.crop(crop).resize((zw*k, zh*k), Image.LANCZOS)
ih = zb.height; lab_h = 34
out = Image.new('RGB', (W*2 + gap, top + H + 16 + lab_h + ih + 12), 'white'); d = ImageDraw.Draw(out)
fL, fM, fS = font(FB, 26), font(FB, 20), font(FR, 18)
d.text((W//2, top//2), 'Before: potted plant, synthetic floaters added', font=fL, fill=(25, 25, 25), anchor='mm')
d.text((W + gap + W//2, top//2), 'After: floater cleanup (409 of 410 floaters removed)', font=fL, fill=(25, 25, 25), anchor='mm')
for img, x in ((b, 0), (a, W + gap)):
    out.paste(img, (x, top))
    dd = ImageDraw.Draw(out)
    dd.rectangle((x + crop[0], top + crop[1], x + crop[2], top + crop[3]), outline=(220, 40, 40), width=3)
y0 = top + H + 16
for img, x, t in ((zb, 0, 'Before, zoom 2x (red box)'), (za, W + gap, 'After, zoom 2x: floaters gone, plant unchanged')):
    d.text((x + W//2, y0 + lab_h//2), t, font=fM, fill=(25, 25, 25), anchor='mm')
    px = x + (W - img.width)//2
    out.paste(img, (px, y0 + lab_h)); d.rectangle((px, y0 + lab_h, px + img.width - 1, y0 + lab_h + ih - 1), outline=(220, 40, 40), width=3)
out.save(os.path.join(D, 'cleanup_plant.png'), optimize=True)

# ---------- before_after.png ----------
TW, TH = 640, 427
rows = [
    ('Snow 0.4\npotted plant', 'work/before_plant.png', 'Before', 'snow_plant_0.4.png', 'After: snow, amount 0.4'),
    ('Snow 0.9\npotted plant', 'work/before_plant.png', 'Before', 'snow_plant_0.9.png', 'After: snow, amount 0.9'),
    ('Snow 0.4\nstreet corner\n(synthetic test scene)', 'work/before_street.png', 'Before', 'snow_street_0.4.png', 'After: snow, amount 0.4'),
    ('Snow 0.9\nstreet corner\n(synthetic test scene)', 'work/before_street.png', 'Before', 'snow_street_0.9.png', 'After: snow, amount 0.9'),
    ('Clouds\nstreet corner\n(synthetic test scene)', 'work/before_street.png', 'Before', 'clouds_street.png', 'After: clouds (auto-frame)'),
    ('Fog, default\ndensity 0.10\nstreet corner\n(synthetic test scene)', 'work/before_street.png', 'Before', 'fog_street.png', 'After: fog, density 0.10'),
    ('Recolour leaves\nautumn orange\npotted plant', 'work/before_plant.png', 'Before', 'recolor_plant.png', 'After: leaves recoloured'),
    ('Floater cleanup\npotted plant\nsynthetic\nfloaters added', 'work/cleanup_before.png', 'Before: synthetic floaters added', 'work/cleanup_after.png', 'After: cleaned (see cleanup_plant.png zoom)'),
]
LW = 250; PAD = 12; HEAD = 70; COLH = 40; FOOT = 46
Wd = LW + 2*TW + 4*PAD
Ht = HEAD + COLH + len(rows)*(TH + PAD) + FOOT
sheet = Image.new('RGB', (Wd, Ht), (255, 255, 255)); d = ImageDraw.Draw(sheet)
d.rectangle((0, 0, Wd, HEAD), fill=(38, 48, 66))
d.text((PAD + 8, HEAD//2), 'splat-edit v0.1.0  -  before / after', font=font(FB, 34), fill='white', anchor='lm')
y = HEAD
d.text((LW//2, y + COLH//2), 'Effect', font=font(FB, 22), fill=(40, 40, 40), anchor='mm')
d.text((LW + PAD + TW//2, y + COLH//2), 'Before', font=font(FB, 22), fill=(40, 40, 40), anchor='mm')
d.text((LW + 2*PAD + TW + TW//2, y + COLH//2), 'After', font=font(FB, 22), fill=(40, 40, 40), anchor='mm')
y += COLH
for i, (label, bp, bt, ap, at) in enumerate(rows):
    if i % 2 == 0: d.rectangle((0, y, Wd, y + TH + PAD), fill=(240, 243, 247))
    d.multiline_text((LW//2, y + PAD//2 + TH//2), label, font=font(FB, 20), fill=(25, 25, 25), anchor='mm', align='center', spacing=6)
    for j, (p, t) in enumerate(((bp, bt), (ap, at))):
        im = load(p).resize((TW, TH), Image.LANCZOS)
        x = LW + PAD + j*(TW + PAD)
        sheet.paste(im, (x, y + PAD//2))
        d.rectangle((x, y + PAD//2, x + TW - 1, y + PAD//2 + TH - 1), outline=(170, 175, 185), width=1)
        # caption tag
        ft = font(FB, 17); tw = d.textlength(t, font=ft)
        ty = y + PAD//2 + TH - 30
        d.rectangle((x + 8, ty, x + 8 + tw + 14, ty + 24), fill=(0, 0, 0))
        d.text((x + 15, ty + 12), t, font=ft, fill='white', anchor='lm')
    y += TH + PAD
d.rectangle((0, y, Wd, Ht), fill=(38, 48, 66))
d.text((Wd//2, y + FOOT//2), 'splat-edit v0.1.0 · Ben Hayward / AI Playground LLC · assisted by Grok · aiplayground.spot', font=font(FR, 20), fill='white', anchor='mm')
sheet.save(os.path.join(D, 'before_after.png'), optimize=True)
print('sheet', sheet.size, os.path.getsize(os.path.join(D, 'before_after.png')))
