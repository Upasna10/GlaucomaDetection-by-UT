import cv2
import numpy as np
import mahotas as mh
import json
from skimage.measure import shannon_entropy
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from load_save import save
def datagen():
    # Load metadata
    meta_data = pd.read_csv("Dataset/glaucoma.csv")
    img_root = "Dataset/ORIGA/ORIGA/Images"
    preprocessed_img_root = "Dataset/ORIGA/Preprocessed_Images"
    feature_extraction_root='Dataset/ORIGA/feature_extraction_Images'
    regions_root = "Dataset/ORIGA/Regions"
    masks_root = "Dataset/ORIGA/Masks"  # New directory for masks

    # Create folders if they don't exist
    os.makedirs(feature_extraction_root, exist_ok=True)
    os.makedirs(preprocessed_img_root, exist_ok=True)
    os.makedirs(regions_root, exist_ok=True)
    os.makedirs(masks_root, exist_ok=True)  # Create masks directory

    # Function to calculate entropy
    def calculate_entropy(image):
        return shannon_entropy(image)

    # Function to calculate energy using the given equation: Energy = Σ (F0(l1, l2))^2
    def calculate_energy(image):
        return np.sum(image ** 2)

    # Function to calculate GLCM properties like Contrast, Correlation, Homogeneity using Mahotas
    def calculate_glcm_features(image):
        haralick_features = mh.features.haralick(image).mean(axis=0)
        contrast = haralick_features[1]  # Contrast
        correlation = haralick_features[2]  # Correlation
        homogeneity = haralick_features[4]  # Homogeneity
        return contrast, correlation, homogeneity

    # Function to segment optic disc and cup (return masks)
    def segment_optic_disc_and_cup(image):
        # Create a mask for the optic disc
        disc_mask = np.zeros_like(image, dtype=np.uint8)
        center = (image.shape[1] // 2, image.shape[0] // 2)
        radius = min(center) // 2
        cv2.circle(disc_mask, center, radius, 255, -1)

        # Create a mask for the optic cup
        cup_mask = np.zeros_like(image, dtype=np.uint8)
        cup_radius = radius // 2
        cv2.circle(cup_mask, center, cup_radius, 255, -1)

        return disc_mask, cup_mask

    # Function to extract features from a specific region
    def extract_region_features(region):
        mean_val = np.mean(region)
        entropy_val = calculate_entropy(region)
        energy_val = calculate_energy(region)
        std_val = np.std(region)
        return mean_val, entropy_val, energy_val, std_val

    # Function to preprocess images and extract features
    def preprocess_and_extract_features(image_path, save_path, regions_path, masks_path):
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Unable to read image at {image_path}")
            return None, None, None

        # Denoising using Bilateral Filter
        denoised_image = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)

        # Convert image to grayscale for CLAHE
        gray_image = cv2.cvtColor(denoised_image, cv2.COLOR_BGR2GRAY)

        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast_enhanced_image = clahe.apply(gray_image)

        # Save the preprocessed image
        preprocessed_image_path = os.path.join(save_path, "preprocess_" + os.path.basename(image_path))
        cv2.imwrite(preprocessed_image_path, contrast_enhanced_image)

        # Extract standard features (mean, entropy, energy)
        mean_val = np.mean(contrast_enhanced_image)
        entropy_val = calculate_entropy(contrast_enhanced_image)
        energy_val = calculate_energy(contrast_enhanced_image)

        # Extract GLCM features (contrast, correlation, homogeneity)
        contrast, correlation, homogeneity = calculate_glcm_features(contrast_enhanced_image)

        # Segment optic disc and optic cup and get their masks
        disc_mask, cup_mask = segment_optic_disc_and_cup(contrast_enhanced_image)

        # Save masks
        disc_mask_path = os.path.join(masks_path, "disc_mask_" + os.path.basename(image_path))
        cup_mask_path = os.path.join(masks_path, "cup_mask_" + os.path.basename(image_path))
        cv2.imwrite(disc_mask_path, disc_mask)
        cv2.imwrite(cup_mask_path, cup_mask)

        # Extract and save original images for the optic disc and cup regions
        optic_disc_region = cv2.bitwise_and(image, image, mask=disc_mask)
        optic_cup_region = cv2.bitwise_and(image, image, mask=cup_mask)

        # Save extracted regions as separate images
        optic_disc_region_path = os.path.join(masks_path, "optic_disc_" + os.path.basename(image_path))
        optic_cup_region_path = os.path.join(masks_path, "optic_cup_" + os.path.basename(image_path))
        cv2.imwrite(optic_disc_region_path, optic_disc_region)
        cv2.imwrite(optic_cup_region_path, optic_cup_region)

        # Extract features from optic disc
        optic_disc_region = cv2.bitwise_and(contrast_enhanced_image, contrast_enhanced_image, mask=disc_mask)
        optic_disc_mean, optic_disc_entropy, optic_disc_energy, optic_disc_std = extract_region_features(
            optic_disc_region)

        # Extract features from optic cup
        optic_cup_region = cv2.bitwise_and(contrast_enhanced_image, contrast_enhanced_image, mask=cup_mask)
        optic_cup_mean, optic_cup_entropy, optic_cup_energy, optic_cup_std = extract_region_features(optic_cup_region)

        # Calculate optic cup-to-disc ratio (for both energy and mean values)
        cup_to_disc_ratio_mean = optic_cup_mean / optic_disc_mean if optic_disc_mean != 0 else 0
        cup_to_disc_ratio_energy = optic_cup_energy / optic_disc_energy if optic_disc_energy != 0 else 0

        # Optionally, extract features from specific regions (inferior, superior, nasal, temporal)
        height, width = contrast_enhanced_image.shape
        mid_x, mid_y = width // 2, height // 2
        regions = {
            'Inferior': contrast_enhanced_image[mid_y:, :],
            'Superior': contrast_enhanced_image[:mid_y, :],
            'Nasal': contrast_enhanced_image[:, :mid_x],
            'Temporal': contrast_enhanced_image[:, mid_x:]
        }

        region_features = {}
        for region_name, region_img in regions.items():
            mean, entropy, energy, std = extract_region_features(region_img)
            region_features[f'{region_name}_Mean'] = mean
            region_features[f'{region_name}_Entropy'] = entropy
            region_features[f'{region_name}_Energy'] = energy
            region_features[f'{region_name}_Std'] = std

        # Serialize the image array to JSON
        image_array_serialized = json.dumps(contrast_enhanced_image.tolist())

        # Return extracted features in a dictionary
        features_dict = {
            'Filename': os.path.basename(image_path),
            'PreprocessedImagePath': preprocessed_image_path,

            # Standard image features
            'Mean': mean_val,
            'Entropy': entropy_val,
            'Energy': energy_val,
            'Contrast': contrast,
            'Correlation': correlation,
            'Homogeneity': homogeneity,

            # Optic disc and cup features
            'OpticDiscMean': optic_disc_mean,
            'OpticDiscEntropy': optic_disc_entropy,
            'OpticDiscEnergy': optic_disc_energy,
            'OpticDiscStd': optic_disc_std,
            'OpticCupMean': optic_cup_mean,
            'OpticCupEntropy': optic_cup_entropy,
            'OpticCupEnergy': optic_cup_energy,
            'OpticCupStd': optic_cup_std,
            'CupToDiscRatioMean': cup_to_disc_ratio_mean,
            'CupToDiscRatioEnergy': cup_to_disc_ratio_energy,


        }

        # Add regional features
        features_dict.update(region_features)

        return features_dict, optic_disc_region, optic_cup_region  # Return masks

    # Function to plot original and mask images
    def plot_image_and_mask(original_image, optic_disc_region, optic_cup_region, filename):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Plot original image
        axes[0].imshow(original_image, cmap='gray')
        axes[0].set_title("Original Image")
        axes[0].axis('off')

        # Plot optic disc mask
        axes[1].imshow(optic_disc_region, cmap='gray')
        axes[1].set_title("Optic Disc Mask")
        axes[1].axis('off')

        # Plot optic cup mask
        axes[2].imshow(optic_cup_region, cmap='gray')
        axes[2].set_title("Optic Cup Mask")
        axes[2].axis('off')

        # Save combined plot as an image file
        combined_image_path = os.path.join(preprocessed_img_root, f"image_and_masks_{filename}")
        plt.savefig(combined_image_path, bbox_inches='tight')
        plt.close(fig)  # Close the figure

    # Function to plot original and regions in one combined plot with the same scale in black and white
    def plot_combined_image(original_image, inferior, superior, nasal, temporal, filename, cmap='gray'):
        fig, axes = plt.subplots(1, 5, figsize=(15, 5))

        # Calculate the global min and max intensity values to keep the same scale
        vmin = min(original_image.min(), inferior.min(), superior.min(), nasal.min(), temporal.min())
        vmax = max(original_image.max(), inferior.max(), superior.max(), nasal.max(), temporal.max())

        # Plot original image
        axes[0].imshow(original_image, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[0].set_title("preprocessed_image")
        axes[0].axis('off')

        # Plot inferior region
        axes[1].imshow(inferior, cmap='plasma', vmin=vmin, vmax=vmax)
        axes[1].set_title("Inferior")
        axes[1].axis('off')

        # Plot superior region
        axes[2].imshow(superior, cmap='plasma', vmin=vmin, vmax=vmax)
        axes[2].set_title("Superior")
        axes[2].axis('off')

        # Plot nasal region
        axes[3].imshow(nasal, cmap='plasma', vmin=vmin, vmax=vmax)
        axes[3].set_title("Nasal")
        axes[3].axis('off')

        # Plot temporal region
        axes[4].imshow(temporal, cmap='plasma', vmin=vmin, vmax=vmax)
        axes[4].set_title("Temporal")
        axes[4].axis('off')

        # Save combined plot as an image file
        combined_image_path = os.path.join(feature_extraction_root, f"combined_{filename}")
        plt.savefig(combined_image_path, bbox_inches='tight')
        # plt.show()

    # Process all images and extract features
    features_list = []
    for idx, filename in enumerate(meta_data['Filename'], 1):
        image_path = os.path.join(img_root, filename)
        print(f'Processing {idx}/{len(meta_data["Filename"])}: {filename}')
        features, disc_mask, cup_mask = preprocess_and_extract_features(image_path, preprocessed_img_root, regions_root,
                                                                        masks_root)
        if features:
            # Extract preprocessed image for plotting
            preprocessed_image = cv2.imread(features['PreprocessedImagePath'], cv2.IMREAD_GRAYSCALE)

            # Plot the original image with its masks
            plot_image_and_mask(preprocessed_image, disc_mask, cup_mask, filename)

            features_list.append(features)

            # Extract regions for plotting
            preprocessed_image = cv2.imread(features['PreprocessedImagePath'], cv2.IMREAD_GRAYSCALE)
            height, width = preprocessed_image.shape
            mid_x, mid_y = width // 2, height // 2
            inferior = preprocessed_image[mid_y:, :]
            superior = preprocessed_image[:mid_y, :]
            nasal = preprocessed_image[:, :mid_x]
            temporal = preprocessed_image[:, mid_x:]

            # Plot the combined image
            plot_combined_image(preprocessed_image, inferior, superior, nasal, temporal, filename)

            # Append features to the list
            features_list.append(features)

    # Load the features DataFrame
    features_df = pd.DataFrame(features_list)

    # Load the original metadata DataFrame
    glaucoma_df = pd.read_csv("Dataset/glaucoma.csv")

    # Merge the two DataFrames on the 'Filename' column
    combined_df = pd.merge(glaucoma_df, features_df, on='Filename', how='inner')

    # Save the combined DataFrame to a new CSV file
    combined_df.to_csv("Dataset/extracted_features.csv", index=False)

    print("Combined CSV saved successfully!")
    print(combined_df)
    # Load the metadata DataFrame (update the path as necessary)
    glaucoma_df = pd.read_csv("Dataset/extracted_features.csv")

    # Display the initial DataFrame
    print("Initial DataFrame:")
    print(glaucoma_df.head())

    # Encode the 'Eye' and 'Set' columns using Label Encoding
    label_encoder_eye = LabelEncoder()
    label_encoder_set = LabelEncoder()

    glaucoma_df['Eye'] = label_encoder_eye.fit_transform(glaucoma_df['Eye'])
    glaucoma_df['Set'] = label_encoder_set.fit_transform(glaucoma_df['Set'])

    # Drop the 'Filename' column
    glaucoma_df.drop(columns=['Filename'], inplace=True)
    glaucoma_df.drop(columns=['PreprocessedImagePath'], inplace=True)

    # Split the dataset into features (X) and target variable (y)
    X = glaucoma_df.drop(columns=['Glaucoma'])  # Features
    y = glaucoma_df['Glaucoma']  # Target variable

    train_data, test_data, train_lab, test_lab = [], [], [], []
    k = [0.2, 0.3]
    for i in range(2):
        # Split the combined data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=k[i])

        train_data.append(X_train)
        test_data.append(X_test)
        train_lab.append(y_train)
        test_lab.append(y_test)

    save('X_train', train_data)
    save('X_test', test_data)
    save('y_train', train_lab)
    save('y_test', test_lab)
# datagen()