import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway, ttest_ind

# Define paths for both sets
data_sets = {
    "set1": {
        "data_dir": r"Y:\Common\BMMB\LSM900 files\Uzer Lab\NN\Experiments_data\2025.09.07_5-12-24-mo-mice_LIV-data\Len_threshold_1um\actin_stat",
        "cell_stat_file": r"Y:\Common\BMMB\LSM900 files\Uzer Lab\NN\Experiments_data\2025.09.07_5-12-24-mo-mice_LIV-data\Len_threshold_1um\cell_stat_cleaned_1um.csv"
    }
}

def process_dataset(data_dir, cell_stat_file, label=""):
    # Step 1: Read all cell CSVs in folder
    all_dfs = []
    for file in os.listdir(data_dir):
        if file.endswith(".csv"):
            file_path = os.path.join(data_dir, file)
            df = pd.read_csv(file_path)

            file_name_no_ext = os.path.splitext(file)[0]
            parts = file_name_no_ext.split("__")
            img_num = parts[0].split("_")[-1]
            cell_num = parts[1].split("_")[2]

            df['file_name'] = file_name_no_ext
            df['Img_num'] = img_num
            df['Cell_num'] = cell_num
            all_dfs.append(df)

    combined_df = pd.concat(all_dfs, ignore_index=True)

    # Step 2: Merge with cell_stat data to get Image_name
    cell_stat_df = pd.read_csv(cell_stat_file)

    combined_df['Img_num'] = combined_df['Img_num'].astype(str)
    combined_df['Cell_num'] = combined_df['Cell_num'].astype(str)
    cell_stat_df['Img_num'] = cell_stat_df['Img_num'].astype(str)
    cell_stat_df['Cell_num'] = cell_stat_df['Cell_num'].astype(str)

    merged_df = combined_df.merge(
        cell_stat_df[['Img_num', 'Cell_num', 'Image_name']].drop_duplicates(),
        on=['Img_num', 'Cell_num'],
        how='inner'
    )

    merged_df = merged_df[['Actin Length', 'Actin Xsection', 'Number of fiber layers',
                           'file_name', 'ID', 'Img_num', 'Cell_num', 'Image_name']].drop_duplicates()

    # Step 3: Extract Age, Condition, and Image Series from Image_name
    merged_df['Age'] = merged_df['Image_name'].str.extract(r'(\d+)(?=mo)').astype(int)
    merged_df['Condition'] = merged_df['Image_name'].str.extract(r'mo_([A-Z]+)')
    merged_df['Image_series'] = merged_df['Image_name'].str.extract(r'(\d+)$').astype(int)

    # Step 4: Compute Actin Volume
    merged_df['Actin Volume'] = merged_df['Actin Length'] * merged_df['Actin Xsection']

    # Step 5: Group by Age, Condition, Image_series, Cell_num
    grouped_df = merged_df.groupby(['Age', 'Condition', 'Image_series', 'Cell_num']).sum(numeric_only=True)

    # Save intermediate outputs
    merged_df.to_csv(f"combined_output_{label}.csv", index=False)
    grouped_df.to_csv(f"grouped_output_{label}.csv", index=False)
    cell_stat_df.to_csv(f"cell_stat_output_{label}.csv", index=False)

    return merged_df, grouped_df, cell_stat_df


# Process both sets
combined_df_set, grouped_df_set1, cell_stat_df_set1 = process_dataset(
    data_sets["set1"]["data_dir"], data_sets["set1"]["cell_stat_file"], label="set1"
)
