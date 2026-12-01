"""Optional file-based foreground extraction experiment."""
import argparse
from pathlib import Path

from PIL import Image


def remove_background(input_path, output_path):
    from rembg import remove

    input_path, output_path = Path(input_path), Path(output_path)
    with Image.open(input_path) as original:
        image = original.convert("RGBA")
    result = remove(image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f"Saved extracted image: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="PNG file with a transparent background")
    options = parser.parse_args()
    remove_background(options.input, options.output)
