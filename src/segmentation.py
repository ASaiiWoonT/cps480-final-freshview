"""Extract a tight RGB crop using a detector mask aligned to the original."""
import numpy as np
from PIL import Image


def extract_crop(image, mask):
    if mask.shape != (image.height, image.width):
        raise ValueError("Detector mask dimensions differ from input image.")
    binary = Image.fromarray(np.uint8(mask > 0.5) * 255)
    bounds = binary.getbbox()
    if bounds is None:
        raise ValueError("Detector returned an empty mask.")
    region = image.crop(bounds)
    background = Image.new("RGB", region.size, (128, 128, 128))
    crop = Image.composite(region, background, binary.crop(bounds))
    return binary, bounds, crop


def foreground_crop(image):
    """Extract one dominant foreground component when a COCO instance mask is unavailable."""
    import cv2

    preview = image.copy()
    preview.thumbnail((384, 384), Image.Resampling.LANCZOS)
    rgb = np.asarray(preview)
    h, w = rgb.shape[:2]
    if min(h, w) < 16 or float(rgb.std(axis=(0, 1)).max()) < 6:
        raise ValueError("Too little foreground detail. Photograph one item against a plain background.")
    margin = max(2, round(min(w,h) * .025))
    mask = np.zeros((h,w), dtype=np.uint8)
    try:
        cv2.setRNGSeed(42)
        cv2.grabCut(rgb, mask, (margin,margin,w-2*margin,h-2*margin),
                    np.zeros((1,65), np.float64), np.zeros((1,65), np.float64), 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error as error:
        raise ValueError("Foreground extraction failed. Try a clearer background.") from error
    foreground = np.uint8((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))
    count, components, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if count <= 1:
        raise ValueError("No distinct foreground. Photograph one centered item.")
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.argmax())
    fraction = areas[largest] / (w*h)
    if not .045 <= fraction <= .85:
        raise ValueError("The item could not be isolated. Leave space around one produce item.")
    if sum(areas >= max(w*h*.035, areas[largest]*.22)) > 1:
        raise ValueError("Several foreground objects are visible. Photograph one item at a time.")
    single = Image.fromarray(np.uint8(components == largest + 1) * 255)
    return extract_crop(image, np.asarray(single.resize(image.size, Image.Resampling.NEAREST)))
