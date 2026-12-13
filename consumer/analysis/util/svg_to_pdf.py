"""Convert one SVG file to a same-directory PDF with the same stem."""

from __future__ import annotations

import argparse
from pathlib import Path

import cairosvg


def convert(svg_path: Path, force: bool = False) -> Path:
    svg_path = Path(svg_path).expanduser().resolve()
    if not svg_path.is_file():
        raise FileNotFoundError(f"SVG input does not exist: {svg_path}")
    if svg_path.suffix.lower() != ".svg":
        raise ValueError(f"input must have an .svg extension: {svg_path}")

    pdf_path = svg_path.with_suffix(".pdf")
    if pdf_path.exists() and not force:
        raise FileExistsError(
            f"PDF output already exists: {pdf_path}; pass --force to overwrite it"
        )

    cairosvg.svg2pdf(url=str(svg_path), write_to=str(pdf_path))
    return pdf_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg", type=Path, help="input SVG file")
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite the same-name PDF if it already exists",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = convert(args.svg, force=args.force)
    print(output)


if __name__ == "__main__":
    main()
