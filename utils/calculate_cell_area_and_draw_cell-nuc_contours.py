import cv2
import os
import numpy as np
import pandas as pd

# Define directories

mask_whole_cell_actin_dir = r"C:\Users\nnina\Desktop\mit_mask"
mask_whole_cell_nuclei_dir = r"C:\Users\nnina\Desktop\nuc_mask"
output_dir = r"C:\Users\nnina\Desktop\3"

# Ensure output directory exists
os.makedirs(output_dir, exist_ok=True)

# Color mapping
def get_color(index):
    colors = {
        0: (0, 255, 0),       # Bright green
        1: (0, 255, 255),     # Bright yellow
        2: (200, 200, 0),     # Light ocean blue
        3: (255, 0, 255),     # Bright magenta
        4: (0, 0, 255),        # Bright red
    }
    return colors.get(index, (255, 255, 255))  # Default to white

# Get list of files
mask_whole_cell_actin_files = os.listdir(mask_whole_cell_actin_dir)
df = pd.DataFrame(columns=['Image_name', 'Cell_num', 'Area'])

for file in mask_whole_cell_actin_files:
    # Read actin and nuclei masks
    mask_whole_cell_actin = cv2.imread(os.path.join(mask_whole_cell_actin_dir, file), cv2.IMREAD_GRAYSCALE)
    mask_whole_cell_actin = cv2.erode(mask_whole_cell_actin, np.ones((21, 21)), iterations=1)
    nuclei_mask = cv2.imread(os.path.join(mask_whole_cell_nuclei_dir, file), cv2.IMREAD_GRAYSCALE)

    dim = nuclei_mask.shape

    # Get contours
    nuclei_cnts = cv2.findContours(nuclei_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    whole_actin_cnts = cv2.findContours(mask_whole_cell_actin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]

    # Create individual masks
    nuclei_masks = [
        cv2.drawContours(np.zeros(dim, dtype="uint8"), [cnt], -1, color=(255), thickness=cv2.FILLED)
        for cnt in nuclei_cnts
    ]
    whole_actin_masks = [
        cv2.dilate(cv2.drawContours(
            np.zeros(dim, dtype="uint8"),
            [cnt], -1, color=(255), thickness=cv2.FILLED),
                   np.ones((15, 15)), iterations=1)
        for cnt in whole_actin_cnts
    ]

    # Pair actin and nuclei masks
    cell_pairs = {'id': [], 'actin': [], 'nuclei': []}
    for i, nuc_mask in enumerate(nuclei_masks):
        max_overlap = 0
        best_actin_mask = None

        for j, actin_mask in enumerate(whole_actin_masks):
            overlap = np.sum(cv2.bitwise_and(actin_mask, nuc_mask))
            if overlap > max_overlap:
                max_overlap = overlap
                best_actin_mask = actin_mask

        if best_actin_mask is not None:
            cell_pairs['id'].append(i)
            cell_pairs['actin'].append(best_actin_mask)
            cell_pairs['nuclei'].append(nuc_mask)

    # Create and save image
    output_image = np.zeros((dim[0], dim[1], 4), dtype="uint8")

    for i, (actin_mask, nuclei_mask) in enumerate(zip(cell_pairs['actin'], cell_pairs['nuclei'])):
        color = get_color(i)

        # Draw actin mask contour
        actin_contours = cv2.findContours(actin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(output_image, actin_contours, -1, (*color, 255), thickness=20)

        # # Draw nucleus mask contour
        nucleus_contours = cv2.findContours(nuclei_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(output_image, nucleus_contours, -1, (*color, 255), thickness=15)

        # Compute area
        area = cv2.contourArea(nucleus_contours[0])
        df = df.append({'Image_name': file, 'Cell_num': i, 'Area': area}, ignore_index=True)

    # Save as PNG with transparency
    output_path = os.path.join(output_dir, os.path.splitext(file)[0] + ".png")
    cv2.imwrite(output_path, output_image)

# Save data to CSV
df.to_csv(os.path.join(output_dir, 'cell_areas.csv'), index=False)
