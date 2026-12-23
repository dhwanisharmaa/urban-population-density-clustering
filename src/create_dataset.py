import pandas as pd
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "india-districts-census-2011.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "delhi_mumbai_2011.csv"
)


# ============================================================
# 2. LOAD 2011 CENSUS DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)


# ============================================================
# 3. CLEAN COLUMN VALUES
# ============================================================

# Remove accidental spaces from column names
df.columns = df.columns.str.strip()

# Remove accidental spaces from State and District names
df["State name"] = df["State name"].astype(str).str.strip()
df["District name"] = df["District name"].astype(str).str.strip()


# ============================================================
# 4. EXTRACT DELHI
# ============================================================

delhi_districts = [
    "Central",
    "East",
    "New Delhi",
    "North",
    "North East",
    "North West",
    "South",
    "South West",
    "West"
]

delhi = df[
    (df["State name"].str.upper() == "NCT OF DELHI") &
    (df["District name"].isin(delhi_districts))
].copy()

# Explicitly identify these observations as Delhi
delhi["City"] = "Delhi"


# ============================================================
# 5. EXTRACT MUMBAI
# ============================================================

mumbai_districts = [
    "Mumbai",
    "Mumbai Suburban"
]

mumbai = df[
    (df["State name"].str.upper() == "MAHARASHTRA") &
    (df["District name"].isin(mumbai_districts))
].copy()

# Explicitly identify these observations as Mumbai
mumbai["City"] = "Mumbai"


# ============================================================
# 6. COMBINE DELHI + MUMBAI
# ============================================================

combined = pd.concat(
    [delhi, mumbai],
    ignore_index=True
)


# ============================================================
# 7. CREATE REGION COLUMN
# ============================================================

combined["Region"] = combined["District name"]


# ============================================================
# 8. AREA DATA
#    2011 geographical area in square kilometres
# ============================================================

area_data = {

    # -------------------------
    # DELHI
    # -------------------------

    ("Delhi", "Central"): 25,
    ("Delhi", "East"): 64,
    ("Delhi", "New Delhi"): 35,
    ("Delhi", "North"): 59,
    ("Delhi", "North East"): 60,
    ("Delhi", "North West"): 440,
    ("Delhi", "South"): 250,
    ("Delhi", "South West"): 421,
    ("Delhi", "West"): 129,

    # -------------------------
    # MUMBAI
    # -------------------------

    ("Mumbai", "Mumbai"): 157,
    ("Mumbai", "Mumbai Suburban"): 446,
}


# ============================================================
# 9. ASSIGN AREA
# ============================================================

combined["Area_km2"] = combined.apply(
    lambda row: area_data.get(
        (row["City"], row["Region"]),
        None
    ),
    axis=1
)


# ============================================================
# 10. CALCULATE POPULATION DENSITY
# ============================================================

combined["Density"] = (
    combined["Population"] / combined["Area_km2"]
).round(2)


# ============================================================
# 11. CREATE DENSITY CLASS
# ============================================================

def classify_density(density):

    if pd.isna(density):
        return "Unknown"

    elif density < 10000:
        return "Low"

    elif density < 20000:
        return "Medium"

    else:
        return "High"


combined["Density_Class"] = combined["Density"].apply(
    classify_density
)


# ============================================================
# 12. ADD YEAR
# ============================================================

combined["Year"] = 2011


# ============================================================
# 13. SELECT ONLY REQUIRED COLUMNS
# ============================================================

final_df = combined[
    [
        "City",
        "Year",
        "Region",
        "Area_km2",
        "Population",
        "Density",
        "Density_Class"
    ]
].copy()


# ============================================================
# 14. SORT DATA
# ============================================================

final_df = final_df.sort_values(
    ["City", "Region"]
).reset_index(drop=True)


# ============================================================
# 15. VALIDATION CHECKS
# ============================================================

print("\nMissing values:")
print(final_df.isnull().sum())


print("\nFinal Delhi + Mumbai dataset:")
print(final_df.to_string(index=False))


print("\nNumber of observations:", len(final_df))


print("\nCities:")
print(final_df["City"].value_counts())


print("\nDensity classes:")
print(final_df["Density_Class"].value_counts())


# ============================================================
# 16. CHECK THAT ONLY DELHI + MUMBAI EXIST
# ============================================================

allowed_cities = {"Delhi", "Mumbai"}

unexpected_cities = set(final_df["City"].unique()) - allowed_cities

if unexpected_cities:
    raise ValueError(
        f"Unexpected cities found: {unexpected_cities}"
    )


# ============================================================
# 17. CHECK EXPECTED NUMBER OF OBSERVATIONS
# ============================================================

if len(delhi) != 9:
    print(
        f"\nWARNING: Expected 9 Delhi regions, "
        f"but found {len(delhi)}."
    )

if len(mumbai) != 2:
    print(
        f"\nWARNING: Expected 2 Mumbai regions, "
        f"but found {len(mumbai)}."
    )


# ============================================================
# 18. CHECK FOR MISSING AREA/DENSITY
# ============================================================

if final_df["Area_km2"].isna().any():
    print("\nWARNING: Some regions have missing area values.")

if final_df["Density"].isna().any():
    print("\nWARNING: Some regions have missing density values.")


# ============================================================
# 19. SAVE PROCESSED DATASET
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 20. SUCCESS MESSAGE
# ============================================================

print("\n==========================================")
print("Dataset successfully created!")
print("==========================================")

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nDataset contains ONLY:")
print("• Delhi")
print("• Mumbai")

print("\nYear:")
print("• 2011")