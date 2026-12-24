"""Makes the app's icon from its logo: a frame that fills up with stripes.

Every size is drawn by itself, on whole pixels. Needs pillow and llvm-rc (LLVM); writes
logo.png for the window and logo.res, which build.rs puts into the Windows program.
"""
import io
import pathlib
import struct
import subprocess
import tempfile

from PIL import Image, ImageChops, ImageDraw

FINE = 16
YELLOW, BLACK = (255, 196, 12, 255), (0, 0, 0, 255)


def logo(n):
    """The same as `theme::logo` in the app."""
    edge, thick, cut, top = round(n * 0.135), max(2, round(n * 0.104)), round(n * 0.229), round(n * 0.46)
    inside = edge + thick
    wide = (n - 2 * inside) / 4
    im = Image.new('RGBA', (n * FINE, n * FINE), YELLOW[:3] + (0,))
    d = ImageDraw.Draw(im)

    def shape(draw, points, fill):
        draw.polygon([(x * FINE, y * FINE) for x, y in points], fill)

    def rect(draw, a, b, c, e, fill):
        draw.rectangle((a * FINE, b * FINE, c * FINE - 1, e * FINE - 1), fill)

    rect(d, 0, 0, n, n, YELLOW)
    rect(d, edge, edge, n - edge, n - edge, BLACK)
    rect(d, inside, inside, n - inside, n - inside, YELLOW)
    stripes = Image.new('L', im.size)
    s = ImageDraw.Draw(stripes)
    low, high = n - inside, n - inside - top
    for i in range(-6, 6, 2):
        x = inside + i * wide
        shape(s, [(x, low), (x + wide, low), (x + wide + high, top), (x + high, top)], 255)
    window = Image.new('L', im.size)
    rect(ImageDraw.Draw(window), inside, top, n - inside, low, 255)
    im.paste(BLACK, mask=ImageChops.multiply(stripes, window))
    gone = Image.new('L', im.size, 255)
    shape(ImageDraw.Draw(gone), [(n, n - cut), (n - cut, n), (n, n)], 0)
    im.putalpha(gone)
    return im.resize((n, n), Image.BOX)


def png(im):
    out = io.BytesIO()
    im.save(out, 'PNG')
    return out.getvalue()


if __name__ == '__main__':
    to = pathlib.Path(__file__).parent.parent / 'crates/app/assets'
    (to / 'logo.png').write_bytes(png(logo(256)))
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    images = []
    for n in sizes:
        im = logo(n)
        if n == 256:
            images.append(png(im))
            continue
        # Small ones as plain pixels, which every part of Windows can read.
        colours = im.transpose(Image.FLIP_TOP_BOTTOM).tobytes('raw', 'BGRA')
        clear = b''.join(
            int(''.join('1' if im.getpixel((x, y))[3] < 128 else '0' for x in range(n)).ljust((n + 31) // 32 * 32, '0'), 2).to_bytes((n + 31) // 32 * 4, 'big')
            for y in reversed(range(n))
        )
        images.append(struct.pack('<IiiHHIIiiII', 40, n, 2 * n, 1, 32, 0, len(colours + clear), 0, 0, 0, 0) + colours + clear)
    ico, at = struct.pack('<HHH', 0, 1, len(sizes)), 6 + 16 * len(sizes)
    for n, data in zip(sizes, images):
        ico += struct.pack('<BBBBHHII', n % 256, n % 256, 0, 0, 1, 32, len(data), at)
        at += len(data)
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        (t / 'logo.ico').write_bytes(ico + b''.join(images))
        (t / 'logo.rc').write_text('1 ICON "logo.ico"\n')
        subprocess.run(['llvm-rc', '/fo', to / 'logo.res', 'logo.rc'], cwd=t, check=True)
