"""Draw the app's red icons: windows/*.ico for the desktop shortcuts, a PNG for the browser.

Usage: python scripts/make_icons.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RED, WHITE = (208, 2, 27, 255), (255, 255, 255, 255)
BIG = 1024
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def base() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGBA", (BIG, BIG), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((24, 24, BIG - 24, BIG - 24), radius=190, fill=RED)
    return im, d


def inspect_icon() -> Image.Image:
    """A magnifying glass with a tick: inspection."""
    im, d = base()
    d.line((640, 640, 840, 840), fill=WHITE, width=120)
    d.ellipse((840 - 60, 840 - 60, 840 + 60, 840 + 60), fill=WHITE)
    d.ellipse((170, 170, 710, 710), outline=WHITE, width=90)
    d.line((300, 450, 410, 560, 590, 340), fill=WHITE, width=80, joint="curve")
    return im


def update_icon() -> Image.Image:
    """A down arrow into a tray: download the latest version."""
    im, d = base()
    d.line((512, 190, 512, 590), fill=WHITE, width=120)
    d.polygon([(280, 490), (744, 490), (512, 740)], fill=WHITE)
    d.line((230, 680, 230, 830, 794, 830, 794, 680), fill=WHITE, width=90, joint="curve")
    return im


def main() -> None:
    (ROOT / "windows").mkdir(exist_ok=True)
    inspect = inspect_icon()
    inspect.save(ROOT / "windows" / "print_inspection.ico", sizes=ICO_SIZES)
    update_icon().save(ROOT / "windows" / "update.ico", sizes=ICO_SIZES)
    inspect.resize((128, 128), Image.LANCZOS).save(ROOT / "printinspect" / "web" / "static" / "icon.png")


if __name__ == "__main__":
    main()
