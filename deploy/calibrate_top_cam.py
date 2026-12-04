"""Click the top-left, top-right, bottom-right, bottom-left border intersections."""
import argparse
import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from deploy.perception_inference import BORDER_XY, TableCamera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    image = mpimg.imread(args.image)
    plt.imshow(image)
    plt.title("Click border centres: TL, TR, BR, BL")
    pixels = plt.ginput(4, timeout=0)
    plt.close()
    config = dict(pixels=pixels, world=BORDER_XY, size=[image.shape[1], image.shape[0]])
    TableCamera(**config)
    args.output.write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
