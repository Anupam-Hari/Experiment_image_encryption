import os
import cv2

from analysis.plots import plot_histogram, plot_correlation_scatter


def visualize_run(algorithm: str, run_id: str, max_images=3):

    base_path = os.path.join("experiments", algorithm, run_id)
    encrypted_path = os.path.join(base_path, "encrypted")

    files = os.listdir(encrypted_path)[:max_images]

    for filename in files:

        img_path = os.path.join(encrypted_path, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        print(f"Visualizing {filename}")

        plot_histogram(img, f"Encrypted Histogram - {filename}")

        for direction in ["horizontal", "vertical", "diagonal"]:
            plot_correlation_scatter(img, direction)


if __name__ == "__main__":

    visualize_run(
        algorithm="logistic_1d",
        run_id="run_20260215_110702",
        max_images=2
    )