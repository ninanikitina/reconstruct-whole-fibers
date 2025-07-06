# Function to create and pad the array, then split into chunks
def pad_and_split_array(array, pad_value):
    """
    Pads the input array if necessary and splits it into chunks.

    Parameters:
    array (numpy.ndarray): The input array to be padded and split.
    pad_value (int): The size of each chunk.

    Returns:
    numpy.ndarray: Array of chunks.
    """
    pad_size_x = (0, -array.shape[0] % pad_value) if array.shape[0] % pad_value != 0 else (0, 0)
    pad_size_y = (0, -array.shape[1] % pad_value) if array.shape[1] % pad_value != 0 else (0, 0)
    pad_size_z = (0, 0)
    pad_size = [pad_size_x, pad_size_y, pad_size_z]
    padded_array = np.pad(array, pad_width=pad_size, mode='constant')
    chunks_x = padded_array.shape[0] // pad_value
    chunks_y = padded_array.shape[1] // pad_value
    chunks = np.array_split(padded_array, chunks_x, axis=0)
    chunks = [np.array_split(chunk, chunks_y, axis=1) for chunk in chunks]
    chunks = np.array(chunks)
    return chunks


# Test the process_chunks function with simulated save (no processing)
def process_chunks(chunks, folders, unet_parm, norm_th_actin):
    mid_cut_img_list = []
    for i, chunk in enumerate(chunks):
        for j, chunk_line in enumerate(chunk):
            print(f"Chunk line {i} column {j} out of {chunks.shape[0] * chunks.shape[1]} chunks")
            #save chank: chaunk folder path: ____________________

            # Simulate saving and UNet processing (no real processing)
            Utils.save_as_8bit(folders["actin_xsection"], folders["actin_xsection_unet"], norm_th_actin)
            run_predict_unet(folders["actin_xsection_unet"], folders["actin_mask"], unet_parm.actin_unet_model,
                             unet_parm.unet_model_scale, unet_parm.unet_model_thrh)

    return mid_cut_img_list


# Function to combine the chunks back into a full array
def combine_chunks(chunks):
    """
    Combine the chunks back into the original shape.

    Parameters:
    chunks (numpy.ndarray): Array of image chunks to be combined.

    Returns:
    numpy.ndarray: The combined array.
    """
    chunks = np.array(chunks)
    combined_chunks_line = np.concatenate(chunks[::-1], axis=1)  # Concatenate along y-axis
    combined_chunks = np.concatenate(combined_chunks_line, axis=0)  # Concatenate along x-axis
    return combined_chunks


# Create circular 3D image with small circle on the left and big circle on the right
def create_circle_image(dim_x, dim_y, dim_z):
    """
    Creates a 3D image with a small circle on the left and a big circle on the right.

    Parameters:
    dim_x (int): Width of the image.
    dim_y (int): Height of the image.
    dim_z (int): Depth of the image.

    Returns:
    numpy.ndarray: 3D image with circles.
    """
    img_2d = np.zeros((dim_x, dim_y), dtype=np.uint8)

    # Draw a small circle on the left
    cv2.circle(img_2d, (dim_y // 4, dim_x // 2), 50, 255, -1)  # Small circle

    # Draw a large circle on the right
    cv2.circle(img_2d, (3 * dim_y // 4, dim_x // 2), 150, 255, -1)  # Large circle

    # Propagate the 2D image along the z-axis
    img_3d = np.stack([img_2d] * dim_z, axis=-1)

    return img_3d


# Mock parameters for the test
folders = {"actin_xsection": "mock_folder_actin_xsection", "actin_xsection_unet": "mock_folder_unet",
           "actin_mask": "mock_folder_mask"}
unet_parm = type("UnetParams", (object,), {"actin_unet_model": None, "unet_model_scale": 1.0, "unet_model_thrh": 0.5})
norm_th_actin = 0.5

# Create a 3D image with circles (dimensions 680, 1543, 55)
image_3d = create_circle_image(680, 1543, 55)

# Split the image into chunks
pad_value = 340  # Example chunk size
chunks = pad_and_split_array(image_3d, pad_value)

# Process chunks (simulated saving)
mid_cut_img_list = process_chunks(chunks, folders, unet_parm, norm_th_actin)

# Combine the chunks back
combined_img = combine_chunks(mid_cut_img_list)

# Display the original and combined image slice for verification
plt.imshow(image_3d[:, :, image_3d.shape[2] // 2], cmap='gray')
plt.title("Original Mid Slice")
plt.show()

plt.imshow(combined_img, cmap='gray')
plt.title("Combined Mid Slice After Processing")
plt.show()