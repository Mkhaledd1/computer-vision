"""Download the Arabic Handwritten Characters Dataset (AHCD) from its GitHub repo.

AHCD: 16,800 characters (alef to yeh, 28 classes) by 60 writers, 32x32 grayscale.
Source: https://github.com/mloey/Arabic-Handwritten-Characters-Dataset (ODbL license)
"""
import os
import subprocess
import zipfile

REPO = "https://github.com/mloey/Arabic-Handwritten-Characters-Dataset"


def main():
    os.makedirs("data", exist_ok=True)
    if not os.path.isdir("data/ahcd"):
        subprocess.run(["git", "clone", "--depth", "1", REPO, "data/ahcd"], check=True)
    with zipfile.ZipFile("data/ahcd/Arabic Handwritten Characters Dataset CSV.zip") as z:
        z.extractall("data/csv")
    print("Data ready in data/csv")


if __name__ == "__main__":
    main()
