import os
import cv2
import numpy as np
import csv
from collections import Counter

def calculate_angle(x1, y1, x2, y2):
    # Calculate the angle of the line in degrees within [0, 180] range
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
    return angle if angle >= 0 else angle + 180

def calculate_parallelness(angles, main_angle, lengs):
    deviations = [abs(main_angle - angle) % 180 for angle in angles]
    deviations = [min(dev, 180 - dev) for dev in deviations]
    sum(np.array(deviations) * np.array(lengs))/sum(lengs)
    return sum(np.array(deviations) * np.array(lengs))/sum(lengs)

def main():
    maximum_project_dir_path = r'C:\Users\nnina\Desktop\Whole_cell_actin_masks\Actin\Max_projection'
    mask_dir_path = r'C:\Users\nnina\Desktop\Whole_cell_actin_masks\Actin\Masks'
    output_folder = r'C:\Users\nnina\Desktop\Whole_cell_actin_masks\Actin\output_hough_transform'
    csv_path = os.path.join(output_folder, 'hough_transform_data.csv')

    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Open CSV file for writing
    with open(csv_path, mode='w', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["Image_Name", "Part_ID", "Main_Angle", "Parallelness", "Line_Count"])

        # Iterate over each .png image file in the maximum_project_dir_path
        for filename in os.listdir(maximum_project_dir_path):
            if filename.endswith(".png"):
                image_path = os.path.join(maximum_project_dir_path, filename)
                image = cv2.imread(image_path)
                mask_path = os.path.join(mask_dir_path, filename)

                if os.path.exists(mask_path):
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask_blurred = cv2.GaussianBlur(mask, (3, 3), 0)
                    _, thresholded_mask = cv2.threshold(mask_blurred, 127, 255, cv2.THRESH_BINARY)
                    kernel = np.ones((3, 3), np.uint8)
                    processed_mask = cv2.erode(thresholded_mask, kernel, iterations=1)
                    contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

                    for i, cnt in enumerate(contours):
                        part_id = f"cell_{i + 1}"
                        contour_mask = np.zeros_like(mask, dtype=np.uint8)
                        cv2.drawContours(contour_mask, [cnt], -1, 255, thickness=cv2.FILLED)
                        image_part = cv2.bitwise_and(image, image, mask=contour_mask)

                        erosed_mask = cv2.erode(contour_mask, np.ones((15, 15), np.uint8), iterations=1)

                        # Apply brightness threshold
                        _, bright_only = cv2.threshold(image_part, 20, 255, cv2.THRESH_BINARY)

                        # Apply Canny edge detection with higher thresholds to focus on strong edges
                        edges = cv2.Canny(image_part, 40, 150)
                        erosed_edges = cv2.bitwise_and(edges, edges, mask=erosed_mask)


                        img_hg = bright_only[:, :, 0]
                        lines = cv2.HoughLinesP(
                            erosed_edges,
                            rho=1,
                            theta=np.pi / 180,
                            threshold=150,
                            minLineLength=100,
                            maxLineGap=10
                        )

                        if lines is not None:
                            # Calculate angles and determine main angle + parallelness parameter
                            angles = [calculate_angle(x1, y1, x2, y2) for line in lines for x1, y1, x2, y2 in [line[0]]]
                            lengs = [np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) for line in lines for x1, y1, x2, y2 in [line[0]]]
                            main_angle = np.median(angles)
                            parallelness = calculate_parallelness(angles, main_angle, lengs)
                            line_count = len(lines)

                            # Draw lines and display angle and parallelness on the image part
                            for line in lines:
                                x1, y1, x2, y2 = line[0]
                                cv2.line(image_part, (x1, y1), (x2, y2), (0, 255, 0), 2)

                            # Add main angle, parallelness, and line count as text on the image
                            text_main_angle = f"Main Angle: {main_angle:.0f}°"
                            text_parallelness = f"Parallelness: {parallelness:.0f}"
                            text_line_count = f"Line Count: {line_count}"
                            cv2.putText(image_part, text_main_angle, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            cv2.putText(image_part, text_parallelness, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            cv2.putText(image_part, text_line_count, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                            # Save main angle, parallelness, and line count for this part to the CSV file
                            csv_writer.writerow([filename, part_id, main_angle, parallelness, line_count])

                        # Save the image part with drawn lines and text in the output folder
                        output_image_path = os.path.join(output_folder, f"{filename.split('.')[0]}_{part_id}_hough.png")
                        cv2.imwrite(output_image_path, image_part)
                else:
                    print(f"No corresponding mask found for {filename}")

    print("Processing completed. Results saved to CSV and output folder.")
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
