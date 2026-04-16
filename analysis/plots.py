import numpy as np
import matplotlib.pyplot as plt


def plot_histogram(image: np.ndarray, title: str):
    plt.figure()
    plt.hist(image.flatten(), bins=256)
    plt.title(title)
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.show()


def plot_correlation_scatter(image: np.ndarray, direction: str):
    if direction == "horizontal":
        x = image[:, :-1].flatten()
        y = image[:, 1:].flatten()
    elif direction == "vertical":
        x = image[:-1, :].flatten()
        y = image[1:, :].flatten()
    elif direction == "diagonal":
        x = image[:-1, :-1].flatten()
        y = image[1:, 1:].flatten()
    else:
        raise ValueError("Invalid direction")

    plt.figure()
    plt.scatter(x[:5000], y[:5000], s=1)
    plt.title(f"{direction.capitalize()} Correlation Scatter")
    plt.xlabel("Pixel 1")
    plt.ylabel("Pixel 2")
    plt.show()