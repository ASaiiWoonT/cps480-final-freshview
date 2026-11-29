from pathlib import Path
from rembg import remove
from PIL import Image


def remove_background(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    image = Image.open(input_path).convert("RGBA")

    result = remove(image)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.save(output_path)

    print(f"Saved extracted image: {output_path}")


if __name__ == "__main__":
    remove_background(
        "data/samples/apple/0_100.jpg",
        "data/processed/apple_extracted.png"
    )