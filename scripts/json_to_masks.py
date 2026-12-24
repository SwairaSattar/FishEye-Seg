"""Convert LabelMe v5.5.0 polygon JSON annotations to 8-bit binary PNG masks (0/255)."""

import argparse
import json
import os
from PIL import Image, ImageDraw


def convert_json_to_masks(json_dir: str, output_dir: str) -> int:
    os.makedirs(output_dir, exist_ok=True)
    converted = 0

    for root, _, files in os.walk(json_dir):
        for filename in sorted(files):
            if not filename.lower().endswith(".json"):
                continue

            json_path = os.path.join(root, filename)
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            height = int(data["imageHeight"])
            width = int(data["imageWidth"])
            mask = Image.new("L", (width, height), 0)
            draw = ImageDraw.Draw(mask)

            for shape in data.get("shapes", []):
                points = [(float(x), float(y)) for x, y in shape.get("points", [])]
                if len(points) >= 3:
                    draw.polygon(points, outline=255, fill=255)

            stem = os.path.splitext(filename)[0]
            out_path = os.path.join(output_dir, f"{stem}.png")
            mask.save(out_path)
            converted += 1

    return converted


def main():
    parser = argparse.ArgumentParser(description="Convert LabelMe JSON polygons to binary PNG masks.")
    parser.add_argument("--json_dir", required=True, help="Directory containing LabelMe JSON files.")
    parser.add_argument("--output_dir", required=True, help="Directory to save 8-bit binary PNG masks.")
    args = parser.parse_args()

    count = convert_json_to_masks(args.json_dir, args.output_dir)
    print(f"Converted {count} LabelMe JSON annotations to binary PNG masks in: {args.output_dir}")


if __name__ == "__main__":
    main()
