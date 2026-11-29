import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse

# Accept each version's DAT output without renaming or overwriting files.
parser = argparse.ArgumentParser()
parser.add_argument("--input", default="RToutput.dat")
parser.add_argument("--output", default="BH.png")
parser.add_argument("--method", default="Numerical integration")
args = parser.parse_args()

print("Loading data...")

with open(args.input) as f:
    line = f.readline().split()
    W, H = int(line[0]), int(line[1])

data = pd.read_csv(args.input, sep=" ", skiprows=1, names=["x", "y", "mask", "pattern"])
if len(data) != W * H:
    raise ValueError("Plot requires a full image (stride=1)")
image = np.zeros((H, W))

for index, row in data.iterrows():
    if row['mask'] == 1:
        image[int(row['y']), int(row['x'])] = row['pattern']
    else:
        image[int(row['y']), int(row['x'])] = 0.0 # Black Hole

plt.figure(figsize=(10, 6), facecolor='black')
plt.imshow(image, cmap='inferno', origin='lower', extent=[-9, 9, -4.5, 4.5])
plt.title(f"Ray Traced Kerr Black Hole (Spin a=0.999)\nGeodesic Integration ({args.method})", color='white')
plt.xlabel("Impact Parameter $\\alpha$", color='white')
plt.ylabel("Impact Parameter $\\beta$", color='white')
plt.tick_params(colors='white')
plt.grid(False)
plt.savefig(args.output, dpi=300, bbox_inches='tight')
plt.show()