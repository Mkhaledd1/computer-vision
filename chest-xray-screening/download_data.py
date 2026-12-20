"""Download the open COVID-19 chest X-ray collection (about 1.1 GB) from GitHub.

Source: https://github.com/ieee8023/covid-chestxray-dataset
Cohen et al., "COVID-19 Image Data Collection", arXiv:2006.11988.
Each image keeps its own license; see metadata.csv in the dataset.
"""
import os
import subprocess

REPO = "https://github.com/ieee8023/covid-chestxray-dataset"

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    if not os.path.isdir("data/covid-chestxray-dataset"):
        subprocess.run(["git", "clone", "--depth", "1", REPO, "data/covid-chestxray-dataset"], check=True)
    print("Data ready in data/covid-chestxray-dataset")
