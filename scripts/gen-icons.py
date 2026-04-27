"""
Spectra — platform icon generator.

Draws the brand mark (bracket + coral photon) with Pillow and emits:

  assets/Spectra.icns   (macOS, bundled into the .app at build time)
  assets/Spectra.ico    (Windows, bundled into the .exe at build time)
  assets/Spectra.png    (reference 1024x1024 flat export)

Why programmatic instead of rasterizing the SVG: avoids pulling in heavy
deps like cairosvg/librsvg, and the brand is simple enough (rounded
square + two chevrons + one circle) that 30 lines of Pillow code beat
any SVG pipeline.

Usage:  python scripts/gen-icons.py
Deps:   pip install pillow    (installed by setup-macos.sh / setup-windows.ps1)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw


# --- Brand palette (matches Brand Book v1.0) -------------------------
INK = (10, 10, 11, 255)          # #0A0A0B — wordmark + bracket
PAPER = (248, 245, 238, 255)     # warm cream — rounded-square backdrop
CORAL = (226, 129, 101, 255)     # #E28165 — the photon
TRANSPARENT = (0, 0, 0, 0)


def draw_icon(size: int) -> Image.Image:
    """Render the Spectra mark at any pixel size. Returns an RGBA image."""
    s = size
    img = Image.new("RGBA", (s, s), TRANSPARENT)
    draw = ImageDraw.Draw(img)

    # All metrics derived from `s` so the icon is crisp at every resolution.
    pad = s * 0.08          # clear space per brand (~one cap-height)
    radius = s * 0.22       # squircle-ish rounded-rectangle corner

    # Paper backdrop — matches the app's light-mode canvas.
    draw.rounded_rectangle(
        [(pad, pad), (s - pad, s - pad)],
        radius=radius,
        fill=PAPER,
    )

    # Bracket marks: two chevrons pointing inward, matching the brand's
    # "⟨·⟩" construction (tip width = 2× cap-height of the coral dot).
    cx, cy = s / 2, s / 2
    bracket_half_h = s * 0.22   # chevron vertical half-height
    bracket_tip_off = s * 0.34  # tip further from center (the "point" of ⟨ or ⟩)
    bracket_end_off = s * 0.18  # ends closer to center
    w = max(2, int(round(s * 0.055)))  # stroke width, close to the wordmark weight

    # Draw each chevron as two separate segments from end → tip. The joint
    # at the tip is already round thanks to Pillow's default stroke caps,
    # but drawing a filled circle at the tip guarantees a clean point even
    # at small sizes where the line caps under-overlap.
    def chevron(side: int) -> None:
        """side = -1 for left `⟨`, +1 for right `⟩`."""
        top = (cx + side * bracket_end_off, cy - bracket_half_h)
        tip = (cx + side * bracket_tip_off, cy)
        bot = (cx + side * bracket_end_off, cy + bracket_half_h)
        draw.line([top, tip], fill=INK, width=w)
        draw.line([tip, bot], fill=INK, width=w)
        # Patch the joint to hide any sub-pixel cap gap.
        r = w / 2
        draw.ellipse(
            [(tip[0] - r, tip[1] - r), (tip[0] + r, tip[1] + r)],
            fill=INK,
        )

    chevron(-1)
    chevron(+1)

    # Coral photon — centered between the brackets.
    dot_r = max(2, int(round(s * 0.055)))
    draw.ellipse(
        [(cx - dot_r, cy - dot_r), (cx + dot_r, cy + dot_r)],
        fill=CORAL,
    )

    return img


def write_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


def build_icns(assets_dir: Path) -> Path | None:
    """macOS: build .icns via iconutil. Silently no-op on other platforms."""
    if sys.platform != "darwin":
        print("skip .icns (not macOS)")
        return None
    if shutil.which("iconutil") is None:
        print("skip .icns (iconutil missing — install Xcode Command Line Tools)")
        return None

    iconset = assets_dir / "Spectra.iconset"
    if iconset.exists():
        shutil.rmtree(iconset, ignore_errors=True)
    iconset.mkdir()

    # Apple's required filename layout.
    sizes = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    for name, px in sizes:
        write_png(draw_icon(px), iconset / name)

    out = assets_dir / "Spectra.icns"
    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset), "-o", str(out)],
        check=True,
    )
    # Keep the .iconset around only if you want to inspect it; remove otherwise.
    # ignore_errors=True tolerates macOS AppleDouble "._*" files on ExFAT volumes.
    shutil.rmtree(iconset, ignore_errors=True)
    return out


def build_ico(assets_dir: Path) -> Path:
    """Windows: Pillow writes multi-size .ico natively. Works on any OS."""
    master = draw_icon(256)
    out = assets_dir / "Spectra.ico"
    # ICO spec maxes out at 256. Include enough sizes for the taskbar,
    # explorer, and installer shell icons.
    master.save(
        out,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return out


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    assets = repo / "assets"
    assets.mkdir(exist_ok=True)

    # Reference PNG (nice for README / marketing / Linux later).
    write_png(draw_icon(1024), assets / "Spectra.png")
    print(f"wrote {assets / 'Spectra.png'}")

    icns = build_icns(assets)
    if icns:
        print(f"wrote {icns}")

    ico = build_ico(assets)
    print(f"wrote {ico}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
