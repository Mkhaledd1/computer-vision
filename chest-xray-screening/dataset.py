"""Select frontal chest X-rays and label them COVID-19 (1) vs other pneumonia (0)."""
import os

import pandas as pd

ROOT = "data/covid-chestxray-dataset"
FRONTAL = {"PA", "AP", "AP Supine", "AP Erect"}
CLASSES = ["other pneumonia", "COVID-19"]


def load_table():
    df = pd.read_csv(os.path.join(ROOT, "metadata.csv"))
    df = df[(df.modality == "X-ray") & (df.view.isin(FRONTAL))]
    df = df[df.finding.str.startswith("Pneumonia", na=False)].copy()
    df["label"] = df.finding.str.contains("COVID-19").astype(int)
    df["path"] = ROOT + "/" + df.folder + "/" + df.filename
    df = df[df.path.map(os.path.exists)]
    # 'PA' = standing, usually outpatients. 'AP' views are often bedside, sicker patients.
    df["view_group"] = df.view.map(lambda v: "PA" if v == "PA" else "AP")
    return df.reset_index(drop=True)
