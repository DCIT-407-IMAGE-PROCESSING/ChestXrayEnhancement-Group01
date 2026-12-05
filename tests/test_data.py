
from lib.data import get_dataset, dataset_summary

# Load the dataset using our configuration file
images = get_dataset()

# Display the number of images loaded
print("Total images loaded:", len(images))

# Generate a summary of the images
summary = dataset_summary(images)

print("\nDataset Summary:")
print(summary)

# Check the image format
first_image = next(iter(images.values()))

print("\nImage verification:")
print("Shape:", first_image.shape)
print("Data type:", first_image.dtype)


# Count normal and abnormal images
normal_count = sum(
    1 for name in images if name.endswith("_0.png")
)

abnormal_count = sum(
    1 for name in images if name.endswith("_1.png")
)

print("\nDataset Class Distribution:")
print("Normal images:", normal_count)
print("Abnormal images:", abnormal_count)
print("Total:", normal_count + abnormal_count)

# Test reproducibility
images_again = get_dataset()

same_selection = list(images.keys()) == list(images_again.keys())

print("\nReproducibility Test:")
print("Same images selected:", same_selection)
images_again = get_dataset()

same_selection = list(images.keys()) == list(images_again.keys())

print("\nReproducibility Test:")
print("Same images selecteds:", same_selection)
