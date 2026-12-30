import pickle
import os
import csv
import json
import logging
import cv2.cv2 as cv2
from pathlib import Path
from datetime import datetime
import numpy as np

from afilament.objects import Utils
from afilament.objects.ConfocalImgReader import ConfocalImgReader
from afilament.objects import Contour
from afilament.objects.Cell import Cell
from afilament.objects.Parameters import UnetParam


class CellAnalyser(object):
    def __init__(self, config):
        self.initial_conf = config
        self.nucleus_channel = config.nucleus_channel
        self.actin_channel = config.actin_channel
        self.confocal_path = config.confocal_img
        self.nuc_theshold = config.nuc_theshold
        self.unet_parm = UnetParam(config)
        self.fiber_min_thr_microns = config.fiber_min_threshold_microns
        self.node_actin_len_th = config.node_actin_len_th
        self.is_plot_fibers = config.is_plot_fibers
        self.is_plot_nodes = config.is_plot_nodes
        self.norm_th_nuc = config.norm_th_nuc
        self.norm_th_actin = config.norm_th_actin
        self.find_biggest_mode = config.find_biggest_mode #"unet" for U-Net mode or "trh" for trh mode
        self.img_resolution = None
        self.is_separate_cap_bottom = config.is_separate_cap_bottom
        self.is_connect_fibers = config.is_connect_fibers
        self.fiber_joint_angle = config.fiber_joint_angle
        self.fiber_joint_distance = config.fiber_joint_distance
        self.nuc_area_min_pixels_num = config.nuc_area_min_pixels_num
        self.cap_bottom_ratio = config.cap_bottom_ratio
        self.is_auto_normalize = config.is_auto_normalized
        self.mask_whole_cell_actin_path = config.mask_whole_cell_actin
        self.mask_whole_cell_nuclei_path = config.mask_whole_cell_nuclei
        self.total_img_number = 0
        self.total_cells_number = 0

        confocal_dir_name = Path(self.confocal_path).stem
        self.output_data_folder = config.output_analysis_path + f"/{confocal_dir_name}"

        self.output_data_folders = self.get_analysis_data_folders(config.output_analysis_path,
                                                                  config.output_verification_path, confocal_dir_name)

        self.temp_folders = {
            "raw": f'../afilament/temp/{confocal_dir_name}/czi_layers',
            "cut_out_nuc": f'../afilament/temp/{confocal_dir_name}/actin_and_nucleus_layers',
            "actin_xsection": f'../afilament/temp/{confocal_dir_name}/actin_layers',
            "actin_xsection_unet": f'../afilament/temp/{confocal_dir_name}/actin_layers_unet',
            "nucleous_xsection": f'../afilament/temp/{confocal_dir_name}/nucleus_layers',
            "nucleous_xsection_unet": f'../afilament/temp/{confocal_dir_name}/nucleus_layers_unet',
            "actin_mask": f'../afilament/temp/{confocal_dir_name}/actin_mask',
            "nucleus_mask": f'../afilament/temp/{confocal_dir_name}/nucleus_mask',
            "nucleus_top_mask": f'../afilament/temp/{confocal_dir_name}/nucleus_top_mask',
            "nucleus_top_img": f'../afilament/temp/{confocal_dir_name}/nucleus_top_img',
            "nuclei_top_masks": f'../afilament/temp/{confocal_dir_name}/nuclei_top_masks',
        }


        for folder in self.temp_folders.values():
            Utils.prepare_folder(folder)

        for folder in self.output_data_folders.values():
            Utils.prepare_folder(folder)

    def get_analysis_data_folders(self, output_analysis_path, output_verification_path, confocal_dir_name):
        output_data_folders = {
            "area_ver": f"{output_verification_path}/{confocal_dir_name}" + "/nuc_area_verification",
            "actin_stat": f"{output_analysis_path}/{confocal_dir_name}"+ '/actin_stat',
            "analysis": f"{output_analysis_path}/{confocal_dir_name}"+ '/agg_stat',
            "middle_xsection": f"{output_verification_path}/{confocal_dir_name}"+ "/middle_xsection",
            "rotatation_verification": f"{output_verification_path}/{confocal_dir_name}" + "/rotatation_verification",
        }

        return output_data_folders


    def analyze_cell(self, img_num, cell_num, nucleus_mask, whole_actin_mask, reader):
        """
        Run analysis of specified cell part, update information in cell and return it
    ---
        Parameters:
        - cell (Cell object): cell to analyse
        - cap = True if apical fibers should be analysed separately False otherwise
        - bottom = True if basal fibers should be analysed separately False otherwise

        """
        cell = Cell(img_num, cell_num)
        self._run_analysis(cell, "whole", nucleus_mask, whole_actin_mask, reader)
        if self.is_separate_cap_bottom:
            self._run_analysis(cell, "cap", nucleus_mask, whole_actin_mask, reader)
            self._run_analysis(cell, "bottom", nucleus_mask, whole_actin_mask, reader)

        return cell


    def save_nuc_verification(self, img_num):
        """
        Save nucleus area verificatin imagies. This function is helpful to verify different settings
        """
        for folder in self.temp_folders.values():
            Utils.prepare_folder(folder)

        reader = ConfocalImgReader(self.confocal_path, self.nucleus_channel, self.actin_channel, img_num)
        reader.read(self.temp_folders["raw"], "whole")
        Utils.get_nuclei_masks(self.temp_folders, self.output_data_folders,
                               reader.image_path, self.nuc_theshold, self.nuc_area_min_pixels_num,
                               self.find_biggest_mode, img_num, self.norm_th_nuc, self.unet_parm)


    def analyze_img(self, img_num):
        """
        Run analysis of the image. Finds all nuclei on the image
        """

        # For metadata statistics
        self.total_img_number += 1

        # To be able visually to verify intermediate steps the program keeps transitional images and all statistic data in the temp folder.
        for folder in self.temp_folders.values():
            Utils.prepare_folder(folder)

        # Step 1: Read confocal microscope image, save images in png 8 bit. Since there are
        # computational power limitations our Unet works only with 8-bit images.
        reader = ConfocalImgReader(self.confocal_path, self.nucleus_channel, self.actin_channel, img_num)
        self.img_resolution = reader.img_resolution
        reader.read(self.temp_folders["raw"], "whole")
        img_name = Path(reader.image_path).name.split(".")[0]

        mask_whole_cell_actin = cv2.imread(
            os.path.join(self.mask_whole_cell_actin_path, img_name + ".png"),
            cv2.IMREAD_GRAYSCALE
        )


        ####FOR BORDER################################# np.ones((21, 21))
        mask_whole_cell_actin = cv2.erode(mask_whole_cell_actin, np.ones((21, 21)), iterations=1)

        nuclei_mask = cv2.imread(
            os.path.join(self.mask_whole_cell_nuclei_path, img_name + ".png"),
            cv2.IMREAD_GRAYSCALE
        )

        dim = nuclei_mask.shape

        # Get contours for nuclei and actin masks
        nuclei_cnts = cv2.findContours(nuclei_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        whole_actin_cnts = cv2.findContours(mask_whole_cell_actin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]

        # Create individual masks for each nucleus and actin contour
        nuclei_masks = [
            cv2.drawContours(
                np.zeros(dim, dtype="uint8"),
                [cnt], -1, color=(255, 255, 255), thickness=cv2.FILLED
            )
            for cnt in nuclei_cnts
        ]

        # ####FOR BORDER################################# np.ones((15, 15)

        whole_actin_masks = [
            cv2.dilate(cv2.drawContours(
                np.zeros(dim, dtype="uint8"),
                [cnt], -1, color=(255, 255, 255), thickness=cv2.FILLED
            ), np.ones((15, 15)),iterations=1)
            for cnt in whole_actin_cnts
        ]

        # Initialize cell pairs dictionary
        cell_pairs = {'id': [], 'actin': [], 'nuclei': []}

        # Find the best nucleus-actin pairing based on maximum overlap
        for i, nuc_mask in enumerate(nuclei_masks):
            max_overlap = 0
            best_actin_mask = None

            for j, actin_mask in enumerate(whole_actin_masks):
                # Compute overlap
                overlap = np.sum(cv2.bitwise_and(actin_mask, nuc_mask))
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_actin_mask = actin_mask

            if best_actin_mask is not None:
                # Append to cell pairs
                cell_pairs["id"].append(i)
                cell_pairs["actin"].append(best_actin_mask)
                cell_pairs["nuclei"].append(nuc_mask)

        # Create a blank mask with the same size as `dim` but make it RGB
        mask = np.zeros((dim[0], dim[1], 3), dtype="uint8")
        # verification_img = find_max_projection(input_folder, identifier, norm_th, show_img=False)

        for i in range(len(cell_pairs["id"])):
            # Create a random color
            color = tuple(np.random.randint(0, 255, 3).tolist())

            # Draw the nucleus contour
            nuc_cnt = cv2.findContours(cell_pairs["nuclei"][i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
            mask = cv2.drawContours(mask, nuc_cnt, -1, color, 2)

            # Draw the actin contour
            actin_cnt = cv2.findContours(cell_pairs["actin"][i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
            mask = cv2.drawContours(mask, actin_cnt, -1, color, 2)

            # Draw ID number near the actin contour's center
            center = Contour.get_cnt_center(nuc_cnt)
            if center:  # Ensure a valid center was calculated
                cv2.putText(mask, str(i), center, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        # The `mask` now contains the drawn contours and IDs
        cv2.imwrite(os.path.join(self.output_data_folders["area_ver"], img_name + ".png"), mask)

        cells = []
        for i, nuc_mask in enumerate(nuclei_masks):

            logger = logging.getLogger(__name__)

            try:
                cell = self.analyze_cell(img_num, cell_pairs['id'][i],
                                         cell_pairs['nuclei'][i], cell_pairs['actin'][i], reader)
                cells.append(cell)
                self.total_cells_number += 1

            except Exception as e:
                logger.error(f"\n----------- \n Img #{img_num} from imege num {img_num} cell num {i} was not analysed. "
                                     f"\n Error: {e} \n----------- \n")
                print("An exception occurred")

        return cells, img_name

    def _run_analysis(self, cell, part, nucleus_mask, mask_whole_cell, reader):
        """
        General logic of cell analysis step by step is represented by this method:
        Step 1: Read confocal microscope image, save images in png 8 bit.
        Step 2: Go through all confocal image slices and find a slice with the biggest nucleus area.
        Step 3: Cut out this area from other slices.
        Step 4: Find rotation angle:
        - "whole" cell based on all layers
        - "cap" on upper half
        - "bottom" on lower "half"
        Step 5: Reconstruct the nucleus.
        Step 6: Reconstruct the specified area (whole/cap/bottom) of actin fibers
        ---
        Parameters:
        - cell (Cell object): cell to analyse
        - part:
            "whole" - analyze whole cell
            "cap" - analyze apic fibers
            "bottom" -  analyze basal fibers
        - biggest_nucleus_mask: an optional parameter, used with "cap" and "bottom" modifiers, ensures
                                that the analyzed (cut out) area for all modifiers is the same

        """
        # To be able visually to verify intermediate steps the program keeps transitional images and all statistic data in the temp folder.
        for folder in self.temp_folders.values():
            Utils.prepare_folder(folder)

        print(f"\n Analyse {part} fibers of the cell # {cell.number}")
        # Step 1: Read confocal microscope image, save images in png 8 bit. Since there are
        # computational power limitations our Unet works only with 8-bit images.
        self.img_resolution = reader.img_resolution
        reader.read(self.temp_folders["raw"], part)

        print("\nGenerate xsection images...")
        # Step 2: Cut out this nucleus mask area from all image slices.
        nucleus_mask = nucleus_mask //255
        mask_whole_cell = mask_whole_cell//255

        if part == "whole":
            Utils.сut_out_mask(nucleus_mask, self.temp_folders["raw"], self.temp_folders["cut_out_nuc"], 'nucleus')
        Utils.сut_out_mask(mask_whole_cell, self.temp_folders["raw"], self.temp_folders["cut_out_nuc"], 'actin')

        # Step 3: Find rotation angle and keep produced by rotation algorithm images (max_progection_img, hough_lines_img)
        # for further visual verification.
        # Finding the rotation angle for "whole" cell based on all layers, for "cap" on upper half, for "bottom" on lower "half"
        # Rotate mask, so area of interest can be catted again after rotation all layers.
        # rot_angle, max_progection_img, hough_lines_img = Utils.find_rotation_angle(temp_folders["cut_out_nuc"], self.norm_th_actin)
        # rotated_mask = Utils.rotate_bound(nucleus_mask, rot_angle)
        #convert nucleus_mask to 1 bit


        cnt_extremes = Contour.get_cnt_extremes(Contour.get_mask_cnt(nucleus_mask))

        # Step 4: Reconstruct the nucleus. Run reconstruction only for the "whole" cell.
        # For "cap" and "bottom" we need only fibers.

        ######### UNCOMMENT LATER ######################################

        if part == "whole":
            cell.analyze_nucleus(cnt_extremes, self.temp_folders, self.unet_parm, self.img_resolution,
                                 self.output_data_folders["analysis"], self.norm_th_nuc, nucleus_mask)

        ######### UNCOMMENT LATER ######################################


        # Step 5:  Reconstruct the specified area (whole/cap/bottom) of actin fibers:
        #  a. For "cap" and "bottom": rotate the whole nucleus again.
        #     It will help us better reconstruct the area of interest since "cap" and "bottom" fibers are not parallel,
        #     and this algorithm requires specific fibers crosssection cut for better reconstruction.
        #     We still need to run an analysis of all layers. It helps us not to cut fiber in the middle.
        #     But decide if fiber is "cap" or "bottom" based on the mean of z  of each individual fiber.
        actin_cnt_extremes = Contour.get_cnt_extremes(Contour.get_mask_cnt(mask_whole_cell))
        cell.analyze_whole_actin_fibers(actin_cnt_extremes, self.temp_folders,
                                             self.unet_parm, part, self.fiber_min_thr_microns,
                                             self.img_resolution, self.is_plot_fibers,
                                             self.is_connect_fibers, self.fiber_joint_angle,
                                             self.fiber_joint_distance, self.cap_bottom_ratio,
                                             self.norm_th_actin, self.is_auto_normalize)
        reader.close()
        return nucleus_mask

    def save_cells_data(self, cells, cap=False, bottom=False, actin_lenght_mode="new"):
        """
        Save whole fiber statistics for each cell in separate file. Save actin object as well.
        """
        for cell in cells:
            # This code block recalculates the length of the actin for the old format.
            # As per our decision for the LIV paper, we are aligning it with the method used in the KASH paper.
            # The formula used for calculating the old length is: old_len = (fiber.xs[-1] - fiber.xs[0]) * resolution.x
            if actin_lenght_mode == "old":
                cell.update_actin_stat_old_format(self.img_resolution)
            elif actin_lenght_mode == 'new':
                cell.update_actin_stat_new_format(self.img_resolution)
            else:
                raise ValueError("actin_lenght_mode should be 'old' or 'new'")


            # save actin fiber statistics
            actin_stat_total_file_path = os.path.join(self.output_data_folders["actin_stat"],
                                                      "img_num_" + str(cell.img_number) + "__cell_num_" + str(cell.number)
                                                      + "_whole_actin_stat.csv")
            cell.actin_total.save_each_fiber_stat(self.img_resolution, self.fiber_min_thr_microns,
                                                  actin_stat_total_file_path)

            if self.is_separate_cap_bottom:
                actin_stat_cap_file_path = os.path.join(self.output_data_folders["actin_stat"],
                                                        "img_num_" + str(cell.img_number) + "__cell_num_" + str(cell.number)
                                                        + "_cap_actin_stat.csv")
                cell.actin_cap.save_each_fiber_stat(self.img_resolution, self.fiber_min_thr_microns,
                                                    actin_stat_cap_file_path)

                actin_stat_bottom_file_path = os.path.join(self.output_data_folders["actin_stat"],
                                                           "img_num_" + str(cell.img_number) + "__cell_num_" + str(cell.number)
                                                           + "_bottom_actin_stat.csv")
                cell.actin_bottom.save_each_fiber_stat(self.img_resolution, self.fiber_min_thr_microns,
                                                       actin_stat_bottom_file_path)


    def save_aggregated_cells_stat(self, cells):
        """
        Save aggregated statistical data in the file specified in folders["agreg_stat"] list
        Each raw of this file represent a cell, colums names are:
        - "Image_name"
        - "Image_number"
        - "Cell_num"
        - "Nucleus_volume, cubic_micrometre"
        - "Nucleus_length, micrometre",
        - "Nucleus_width, micrometre",
        - "Nucleus_high, micrometre"
        - "Nucleus_total_intensity"
        - "Total_fiber_num",
        - "Cap_fiber_num"
        - "Bottom_fiber_num",
        - "Total_fiber_volume, cubic_micrometre"
        - "Cap_fiber_volume, cubic_micrometre"
        - "Bottom_fiber_volume, cubic_micrometre"
        - "Total_fiber_length, micrometre"
        - "Cap_fiber_length, micrometre"
        - "Bottom_fiber_length, micrometre"
        - "Fiber_intensity_whole"
        - "Fiber_intensity_cap"
        - "Fiber_intensity_bottom"
        - "F-actin_signal_intensity_whole"
        - "F-actin_signal_intensity_cap"
        - "F-actin_signal_intensity_bottom"
        - "Nodes_total, #"
        - "Nodes_total, #"
        - "Nodes_bottom, #"
        """
        if self.is_separate_cap_bottom:
            header_row = ["Image_name", "Img_num", "Cell_num", "Nucleus_volume, cubic_micrometre",
                          "Nucleus_length, micrometre", "Nucleus_width, micrometre",
                          "Nucleus_high, micrometre",
                          "Nucleus_total_intensity", "Total_fiber_num", "Cap_fiber_num", "Bottom_fiber_num",
                          "Total_fiber_volume, cubic_micrometre",
                          "Cap_fiber_volume, cubic_micrometre", "Bottom_fiber_volume, cubic_micrometre",
                          "Total_fiber_length, micrometre",
                          "Cap_fiber_length, micrometre", "Bottom_fiber_length, micrometre",
                          "Fiber_intensity_whole",
                          "Fiber_intensity_cap", "Fiber_intensity_bottom",
                          "F-actin_signal_intensity_whole",
                          "F-actin_signal_intensity_cap", "F-actin_signal_intensity_bottom",
                          "Branching_nodes_total, #", "Branching_nodes_cap, #", "Branching_nodes_bottom, #"
                          ]
            path = os.path.join(self.output_data_folders["analysis"], 'aggregated_stat.csv')
            with open(path, mode='w') as stat_file:
                csv_writer = csv.writer(stat_file, delimiter=',')
                csv_writer.writerow(header_row)
                for cell in cells:
                    csv_writer.writerow([str(self.confocal_path)] + cell.get_aggregated_cell_stat(
                        self.is_separate_cap_bottom,
                        self.fiber_min_thr_microns,
                        self.img_resolution,
                        self.node_actin_len_th
                    ))
        else:
            header_row = ["Image_name","Img_num", "Cell_num", "Nucleus_volume, cubic_micrometre", "Nucleus_length, micrometre",
                          "Nucleus_width, micrometre", "Nucleus_high, micrometre",
                          "Nucleus_total_intensity", "Total_fiber_num",
                          "Total_fiber_volume, cubic_micrometre", "Total_fiber_length, micrometre",
                          "Fiber_intensity_whole", "F-actin_signal_intensity_whole", "Branching_nodes_total, #", "GPC", "DPC"]
            path = os.path.join(self.output_data_folders["analysis"], 'cell_stat.csv')
            with open(path, mode='w') as stat_file:
                csv_writer = csv.writer(stat_file, delimiter=',')
                csv_writer.writerow(header_row)
                for cell in cells:
                    csv_writer.writerow([str(self.confocal_path)] + cell.get_aggregated_cell_stat(
                        self.is_separate_cap_bottom,
                        self.fiber_min_thr_microns,
                        self.img_resolution,
                        self.node_actin_len_th
                    ))

        print("Stat created")

    def add_aggregated_cells_stat(self, cell_stat_list, cells, img_name):
        """
        Save aggregated statistical data in the file specified in folders["agreg_stat"] list
        Each raw of this file represent a cell, colums names are:
        - "Image_name"
        - "Image_number"
        - "Cell_num"
        - "Nucleus_volume, cubic_micrometre"
        - "Nucleus_length, micrometre",
        - "Nucleus_width, micrometre",
        - "Nucleus_high, micrometre"
        - "Nucleus_total_intensity"
        - "Total_fiber_num",
        - "Cap_fiber_num"
        - "Bottom_fiber_num",
        - "Total_fiber_volume, cubic_micrometre"
        - "Cap_fiber_volume, cubic_micrometre"
        - "Bottom_fiber_volume, cubic_micrometre"
        - "Total_fiber_length, micrometre"
        - "Cap_fiber_length, micrometre"
        - "Bottom_fiber_length, micrometre"
        - "Fiber_intensity_whole"
        - "Fiber_intensity_cap"
        - "Fiber_intensity_bottom"
        - "F-actin_signal_intensity_whole"
        - "F-actin_signal_intensity_cap"
        - "F-actin_signal_intensity_bottom"
        - "Branching_nodes_total, #"
        - "Branching_nodes_cap, #"
        - "Branching_nodes_bottom, #"
        """
        for cell in cells:
            cell_stat_list.append([str(img_name)] + cell.get_aggregated_cell_stat(
                self.is_separate_cap_bottom,
                self.fiber_min_thr_microns,
                self.img_resolution,
                self.node_actin_len_th
            ))
        return cell_stat_list

    def save_aggregated_cells_stat_list(self, stat_list):
        """
        Save aggregated statistical data in the file specified in folders["agreg_stat"] list
        Each raw of this file represent a cell, colums names are:
        - "Image_name"
        - "Image_number"
        - "Cell_num"
        - "Nucleus_volume, cubic_micrometre"
        - "Nucleus_length, micrometre",
        - "Nucleus_width, micrometre",
        - "Nucleus_high, micrometre"
        - "Nucleus_total_intensity"
        - "Total_fiber_num",
        - "Cap_fiber_num"
        - "Bottom_fiber_num",
        - "Total_fiber_volume, cubic_micrometre"
        - "Cap_fiber_volume, cubic_micrometre"
        - "Bottom_fiber_volume, cubic_micrometre"
        - "Total_fiber_length, micrometre"
        - "Cap_fiber_length, micrometre"
        - "Bottom_fiber_length, micrometre"
        - "Fiber_intensity_whole"
        - "Fiber_intensity_cap"
        - "Fiber_intensity_bottom"
        - "F-actin_signal_intensity_whole"
        - "F-actin_signal_intensity_cap"
        - "F-actin_signal_intensity_bottom"
        - "Branching_nodes_total, #"
        - "Branching_nodes_cap, #"
        - "Branching_nodes_bottom, #"
        """
        if self.is_separate_cap_bottom:
            header_row = ["Image_name", "Img_num", "Cell_num", "Nucleus_volume, cubic_micrometre",
                          "Nucleus_length, micrometre", "Nucleus_width, micrometre",
                          "Nucleus_high, micrometre",
                          "Nucleus_total_intensity", "Total_fiber_num", "Cap_fiber_num", "Bottom_fiber_num",
                          "Total_fiber_volume, cubic_micrometre",
                          "Cap_fiber_volume, cubic_micrometre", "Bottom_fiber_volume, cubic_micrometre",
                          "Total_fiber_length, micrometre",
                          "Cap_fiber_length, micrometre", "Bottom_fiber_length, micrometre",
                          "Fiber_intensity_whole",
                          "Fiber_intensity_cap", "Fiber_intensity_bottom",
                          "F-actin_signal_intensity_whole",
                          "F-actin_signal_intensity_cap", "F-actin_signal_intensity_bottom",
                          "Branching_nodes_total, #", "Branching_nodes_cap, #", "Branching_nodes_bottom, #", "GPC", "DPC"]

        else:
            header_row = ["Image_name","Img_num", "Cell_num", "Nucleus_volume, cubic_micrometre", "Nucleus_length, micrometre",
                          "Nucleus_width, micrometre", "Nucleus_high, micrometre",
                          "Nucleus_total_intensity", "Total_fiber_num",
                          "Total_fiber_volume, cubic_micrometre", "Total_fiber_length, micrometre",
                          "Fiber_intensity_whole", "F-actin_signal_intensity_whole", "Branching_nodes_total, #", "GPC", "DPC"]

        path = os.path.join(self.output_data_folders["analysis"], 'cell_stat.csv')
        with open(path, mode='w') as stat_file:
            csv_writer = csv.writer(stat_file, delimiter=',')
            csv_writer.writerow(header_row)
            for raw in stat_list:
                csv_writer.writerow(raw)

        print("Aggregated stat created")

    def save_config(self, is_recalculated, img_folder):
        # Add additional information
        analysis_date = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
        self.initial_conf.analysis_date_time = analysis_date
        self.initial_conf.total_img_number = self.total_img_number
        self.initial_conf.total_cells_number = self.total_cells_number
        self.initial_conf.fiber_min_thr_microns = self.fiber_min_thr_microns
        # Serializing json
        json_conf_str = json.dumps(self.initial_conf, indent=4, default=lambda o: o.__dict__,
            sort_keys=True)

        if is_recalculated:
            # Writing to sample.json in analysis output folder
            file_path = os.path.join(img_folder, "analysis_configurations.json")
            with open(file_path, "w") as outfile:
                outfile.write(json_conf_str)

        # Writing to sample.json in analysis output folder
        file_path = os.path.join(self.output_data_folders["analysis"], "analysis_configurations.json")
        with open(file_path, "w") as outfile:
            outfile.write(json_conf_str)





