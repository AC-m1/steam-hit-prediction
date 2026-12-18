"""Central paths and reproducibility settings."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
DATA_DIR = PROJECT_ROOT / "data"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RANDOM_STATE = 42

PRIMARY_ANALYSIS_START_YEAR = 2010
TRAIN_END_YEAR = 2022
VALIDATION_YEAR = 2023
FINAL_TEST_YEAR = 2024
TEMPORAL_CV_VALIDATION_YEARS = (2019, 2020, 2021, 2022)

PRIMARY_TARGET_ID = "owner_lower_ge_100k"
PRIMARY_TARGET_THRESHOLD = 100_000

PRIMARY_PREDICTOR_SOURCE_COLUMNS = (
    "Name",
    "Release date",
    "Required age",
    "About the game",
    "Supported languages",
    "Full audio languages",
    "Website",
    "Support url",
    "Support email",
    "Windows",
    "Mac",
    "Linux",
    "Notes",
    "Developers",
    "Publishers",
    "Categories",
    "Genres",
    "Screenshots",
)

LEAKAGE_BLACKLIST = (
    "AppID",
    "Estimated owners",
    "Peak CCU",
    "Price",
    "Discount",
    "DLC count",
    "Reviews",
    "Header image",
    "Metacritic score",
    "Metacritic url",
    "User score",
    "Positive",
    "Negative",
    "Achievements",
    "Recommendations",
    "Average playtime forever",
    "Average playtime two weeks",
    "Median playtime forever",
    "Median playtime two weeks",
    "Tags",
)

RAW_DATA_CANDIDATES = (
    PROJECT_ROOT / "data" / "raw" / "steam_cleaned_2026.csv",
    PROJECT_ROOT / "steam_cleaned_2026.csv",
)

EXPECTED_COLUMNS = (
    "AppID",
    "Name",
    "Release date",
    "Estimated owners",
    "Peak CCU",
    "Required age",
    "Price",
    "Discount",
    "DLC count",
    "About the game",
    "Supported languages",
    "Full audio languages",
    "Reviews",
    "Header image",
    "Website",
    "Support url",
    "Support email",
    "Windows",
    "Mac",
    "Linux",
    "Metacritic score",
    "Metacritic url",
    "User score",
    "Positive",
    "Negative",
    "Achievements",
    "Recommendations",
    "Notes",
    "Average playtime forever",
    "Average playtime two weeks",
    "Median playtime forever",
    "Median playtime two weeks",
    "Developers",
    "Publishers",
    "Categories",
    "Genres",
    "Tags",
    "Screenshots",
)
