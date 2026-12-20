"""Download 5 tomato classes of PlantVillage (about 7,600 photos, 130 MB) from GitHub.

Source: https://github.com/spMohanty/PlantVillage-Dataset (raw/color), CC BY-SA 3.0
Only the needed folders are fetched with a sparse checkout.
"""
import os
import subprocess

REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
CLASSES = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight",
           "Tomato___Bacterial_spot", "Tomato___Leaf_Mold"]


def main():
    os.makedirs("data", exist_ok=True)
    dest = "data/plantvillage"
    if not os.path.isdir(dest):
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, dest], check=True)
    subprocess.run(["git", "-C", dest, "sparse-checkout", "set"] + [f"raw/color/{c}" for c in CLASSES], check=True)
    for c in CLASSES:
        print(c, len(os.listdir(f"{dest}/raw/color/{c}")))


if __name__ == "__main__":
    main()
