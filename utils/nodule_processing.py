import time
import javabridge
import bioformats
import logging
import json
from pathlib import Path
import numpy as np
import cv2
import pandas as pd

from types import SimpleNamespace
from afilament.objects.CellAnalyser import CellAnalyser, Utils
from afilament.objects.ConfocalImgReader import ConfocalImgReader

def main():
    # ---- Config ----
    with open("../afilament/config.json", "r") as f:
        config = json.load(f, object_hook=lambda d: SimpleNamespace(**d))

    img_nums = range(497)

    raw_img_dir = Path(r"C:\Users\nnina\Desktop\1")
    masks_dir   = Path(r"Y:\Common\BMMB\LSM900 files\Uzer Lab\NN\temp\masks\Set_3_4_5")
    Utils.prepare_folder(str(raw_img_dir))  # once, not inside the loop

    logging.basicConfig(
        filename="../afilament/myapp.log",
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    logger = logging.getLogger(__name__)

    rows = []  # collect rows here

    start = time.time()
    javabridge.start_vm(class_path=bioformats.JARS)
    try:
        analyser = CellAnalyser(config)

        for img_num in img_nums:
            try:
                analyser.save_nuc_verification(img_num)

                reader = ConfocalImgReader(
                    config.confocal_img, config.nucleus_channel, config.actin_channel, img_num
                )
                reader.read(str(raw_img_dir), "whole")

                img_base = Path(reader.image_path).stem

                # nucleus projection (not normalized)
                _, max_proj = Utils.find_max_projection_histogram_based(str(raw_img_dir), "nucleus")
                if max_proj is None:
                    logger.warning(f"Image {img_base}: max projection is None, skipping.")
                    continue

                mask_path = masks_dir / f"{img_base}.png"

                # Default: row when no mask or empty
                def add_row(mask_exist: bool, nodule_id: int = 0,
                            area: float = np.nan, intensity: float = np.nan):
                    rows.append({
                        "microscope_image_name": img_base,
                        "mask_exist": bool(mask_exist),
                        "image_id": int(img_num),
                        "nodule_id": int(nodule_id),
                        "nodule_area": float(area) if not np.isnan(area) else np.nan,
                        "nodule_intensity": float(intensity) if not np.isnan(intensity) else np.nan,
                    })

                if not mask_path.exists():
                    # No mask file found
                    add_row(mask_exist=False, nodule_id=0, area=np.nan, intensity=np.nan)
                    continue

                mask_nodule = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask_nodule is None:
                    # Failed to read mask file
                    add_row(mask_exist=False, nodule_id=0, area=np.nan, intensity=np.nan)
                    continue

                # Ensure binary mask
                _, mask_bin = cv2.threshold(mask_nodule, 127, 255, cv2.THRESH_BINARY)

                # Find contours
                contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

                if len(contours) == 0:
                    # Mask exists but no nodules
                    add_row(mask_exist=True, nodule_id=0, area=0.0, intensity=0.0)
                    continue

                h, w = max_proj.shape[:2]

                # Compute area & intensity per contour
                for idx, cnt in enumerate(contours, start=1):
                    # Draw a filled mask for this contour
                    current_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.drawContours(current_mask, [cnt], -1, color=255, thickness=cv2.FILLED)

                    area = int(np.count_nonzero(current_mask))
                    # boolean indexing for clarity
                    intensity = float(max_proj[current_mask > 0].sum())

                    add_row(mask_exist=True, nodule_id=idx, area=area, intensity=intensity)

            except Exception as e:
                logger.exception(
                    f"\n----------- \n Img #{img_num} from file {config.confocal_img} "
                    f"was not analysed. \n Error: {e} \n----------- \n"
                )

        # Build DataFrame once
        df = pd.DataFrame(rows, columns=[
            "microscope_image_name", "mask_exist", "image_id",
            "nodule_id", "nodule_area", "nodule_intensity"
        ])

        # Enforce dtypes
        df = df.astype({
            "microscope_image_name": "string",
            "mask_exist": "bool",
            "image_id": "int64",
            "nodule_id": "int64",
            "nodule_area": "float64",
            "nodule_intensity": "float64",
        }, errors="ignore")

        df.to_csv("nodule_output.csv", index=False)
        logger.info(f"Completed in {time.time() - start:.2f}s. Rows: {len(df)}")

    finally:
        javabridge.kill_vm()


if __name__ == "__main__":
    main()
