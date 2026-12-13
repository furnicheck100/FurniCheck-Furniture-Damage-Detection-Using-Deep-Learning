"""Shared full-image preprocessing: EXIF fix -> RGB -> aspect-preserving Lanczos resize -> neutral grey padding."""
import io
import numpy as np
from PIL import Image, ImageOps

SIZES = (224, 448)
PAD_RGB = (127, 127, 127)
MAX_PIXELS = 64_000_000                          # reject absurdly large images


def load_rgb(source):
    """Path, bytes or PIL image -> EXIF-corrected RGB image."""
    if isinstance(source, Image.Image): im = source
    elif isinstance(source, (bytes, bytearray)): im = Image.open(io.BytesIO(source))
    else: im = Image.open(source)
    if im.width * im.height > MAX_PIXELS: raise ValueError('too many pixels')
    im.load()                                    # raises on truncated files
    im = ImageOps.exif_transpose(im)
    if im.mode in ('RGBA', 'LA', 'PA') or 'transparency' in im.info:     # paint transparency with the padding grey
        rgba = im.convert('RGBA')
        return Image.alpha_composite(Image.new('RGBA', rgba.size, PAD_RGB + (255,)), rgba).convert('RGB')
    return im.convert('RGB')                     # also handles grayscale, palette and CMYK


def preprocess_image(source, sizes=SIZES):
    """Return ({size: square PIL image}, info). Info holds the original size, scale, content box and padding fraction."""
    im = load_rgb(source)
    canvases, info = {}, {'width': im.width, 'height': im.height}
    for s in sizes:
        scale = min(s / im.width, s / im.height)
        w, h = min(s, max(1, round(im.width * scale))), min(s, max(1, round(im.height * scale)))
        x0, y0 = (s - w) // 2, (s - h) // 2
        canvas = Image.new('RGB', (s, s), PAD_RGB)
        canvas.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x0, y0))
        canvases[s] = canvas
        info[s] = dict(scale=scale, box=(x0, y0, x0 + w, y0 + h), pad_fraction=1 - w * h / (s * s))
    return canvases, info


def preprocess_to_array(source, size):
    """uint8 array (size, size, 3) for inference."""
    return np.asarray(preprocess_image(source, (size,))[0][size])
