from pathlib import Path

import pandas as pd


SST_COLUMNS = {
    "mean temperature kelvin": "mean_temperature_kelvin",
    "mean temperature deg C": "mean_temperature_celsius",
    "mean temperature uncertainty": "mean_temperature_uncertainty",
    "fraction of sea-ice-covered ocean": "fraction_of_sea_ice_covered_ocean",
}


def _get_csv_files(directory):
    """Return sorted CSV paths after validating that the directory exists."""
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {directory}")
    return sorted(directory.glob("*.csv"))


def _parse_dates(date_series, file_path):
    """Parse a date column and fail clearly instead of silently dropping bad dates."""
    parsed = pd.to_datetime(date_series, errors="coerce")
    invalid_mask = parsed.isna()
    if invalid_mask.any():
        examples = date_series.loc[invalid_mask].head(5).tolist()
        raise ValueError(
            f"File '{file_path}' contains {int(invalid_mask.sum())} "
            f"missing or invalid date value(s). Examples: {examples}"
        )
    return parsed


def inspect_file(file_path, dataset_type, chunksize=100_000):
    """Inspect a CSV file in chunks without loading the entire file into memory."""
    file_path = Path(file_path)
    if chunksize <= 0:
        raise ValueError("chunksize must be a positive integer.")

    # Read the header separately so header-only CSV files are handled safely.
    header = pd.read_csv(file_path, nrows=0)
    column_names = header.columns.tolist()
    if not column_names:
        raise ValueError(f"CSV file has no columns: {file_path}")

    total_rows = 0
    missing_counts = pd.Series(0, index=column_names, dtype="int64")
    data_types = None
    preview = pd.DataFrame(columns=column_names)

    for chunk in pd.read_csv(file_path, chunksize=chunksize):
        if data_types is None:
            data_types = chunk.dtypes.astype(str).to_dict()
            preview = chunk.head(3).copy()
        total_rows += len(chunk)
        missing_counts = missing_counts.add(chunk.isna().sum(), fill_value=0)

    if data_types is None:
        # Header-only file: infer no data types rather than failing on None.
        data_types = {column: "unknown (no data rows)" for column in column_names}

    return {
        "Dataset": dataset_type,
        "File": file_path.name,
        "Rows": total_rows,
        "Columns": len(column_names),
        "Column Names": column_names,
        "Data Types": data_types,
        "Missing Values": missing_counts.astype(int).to_dict(),
        "Preview": preview,
    }


def build_dataset_inventory(train_dir, test_dir, chunksize=100_000):
    """Inspect all CSV files in the training and testing directories."""
    dataset_inventory = []
    for directory, dataset_type in ((train_dir, "Train"), (test_dir, "Test")):
        for file_path in _get_csv_files(directory):
            dataset_inventory.append(inspect_file(file_path, dataset_type, chunksize))
    return dataset_inventory


def analyze_date_alignment(directory, dataset_name):
    """Analyze date coverage across CSV files, rejecting invalid or duplicate dates."""
    csv_files = _get_csv_files(directory)
    if not csv_files:
        raise ValueError(f"No CSV files found in {directory}")

    date_sets = {}
    for file_path in csv_files:
        df = pd.read_csv(file_path, usecols=["date"])
        dates = _parse_dates(df["date"], file_path)
        if dates.duplicated().any():
            duplicate_examples = dates.loc[dates.duplicated(keep=False)].head(5).tolist()
            raise ValueError(
                f"File '{file_path}' contains duplicate dates. "
                f"Examples: {duplicate_examples}"
            )
        date_sets[file_path.name] = set(dates)

    all_dates = set.union(*date_sets.values())
    common_dates = set.intersection(*date_sets.values())

    alignment_summary = []
    for file_name, dates in date_sets.items():
        alignment_summary.append({
            "Dataset": dataset_name,
            "File": file_name,
            "Available Dates": len(dates),
            "Missing Compared to Union": len(all_dates - dates),
            "Common Dates": len(dates & common_dates),
        })

    return {
        "all_dates": all_dates,
        "common_dates": common_dates,
        "summary": pd.DataFrame(alignment_summary),
        "excluded_dates": sorted(all_dates - common_dates),
    }


def build_date_availability_matrix(directory):
    """Build a binary date-availability matrix for all CSV files in a directory."""
    csv_files = _get_csv_files(directory)
    if not csv_files:
        raise ValueError(f"No CSV files found in {directory}")

    date_data = {}
    for file_path in csv_files:
        df = pd.read_csv(file_path, usecols=["date"])
        dates = _parse_dates(df["date"], file_path)
        if dates.duplicated().any():
            raise ValueError(f"File '{file_path}' contains duplicate dates.")
        if file_path.stem in date_data:
            raise ValueError(
                f"Multiple CSV files share the same filename stem: '{file_path.stem}'."
            )
        date_data[file_path.stem] = set(dates)

    all_dates = sorted(set.union(*date_data.values()))
    availability = pd.DataFrame(index=pd.DatetimeIndex(all_dates, name="date"))
    for file_name, dates in date_data.items():
        availability[file_name] = [int(date in dates) for date in all_dates]
    return availability


def inspect_dataset_columns(directory, dataset_name):
    """Inspect column names and inferred data types from the first five rows."""
    csv_files = _get_csv_files(directory)
    if not csv_files:
        raise ValueError(f"No CSV files found in {directory}")

    column_records = []
    for file_path in csv_files:
        df = pd.read_csv(file_path, nrows=5)
        for column in df.columns:
            column_records.append({
                "Dataset": dataset_name,
                "File": file_path.name,
                "Column": column,
                "Data Type": str(df[column].dtype),
            })
    return pd.DataFrame(column_records)


def get_rename_mapping(file_name, columns):
    """Build the project-specific column-renaming map for a CSV file."""
    file_name = str(file_name).lower()
    columns = list(columns)
    mapping = {}

    if "sst_cameroon" in file_name:
        prefix = "sst_cameroon"
    elif "sst_indian_ocean" in file_name:
        prefix = "sst_indian_ocean"
    else:
        prefix = None

    if prefix:
        for old_name, new_name in SST_COLUMNS.items():
            if old_name in columns:
                mapping[old_name] = f"{prefix}_{new_name}"

    if "vapor_pressure_dificit" in columns:
        mapping["vapor_pressure_dificit"] = "vapor_pressure_deficit"

    renamed_columns = [mapping.get(column, column) for column in columns]
    if len(renamed_columns) != len(set(renamed_columns)):
        duplicates = sorted({
            column for column in renamed_columns
            if renamed_columns.count(column) > 1
        })
        raise ValueError(
            f"Column renaming for '{file_name}' would create duplicate columns: "
            f"{duplicates}"
        )
    return mapping


def build_rename_preview(train_dir, test_dir):
    """Return a preview of all project-specific column renames."""
    rename_records = []
    for directory, dataset_name in ((train_dir, "Train"), (test_dir, "Test")):
        for file_path in _get_csv_files(directory):
            df = pd.read_csv(file_path, nrows=5)
            mapping = get_rename_mapping(file_path.name, df.columns)
            for old_name, new_name in mapping.items():
                rename_records.append({
                    "Dataset": dataset_name,
                    "File": file_path.name,
                    "Original Column": old_name,
                    "New Column": new_name,
                })
    return pd.DataFrame(rename_records)


def load_and_standardize_datasets(directory):
    """Load CSV files, standardize known columns, parse dates, and sort by date."""
    csv_files = _get_csv_files(directory)
    if not csv_files:
        raise ValueError(f"No CSV files found in {directory}")

    datasets = {}
    for file_path in csv_files:
        df = pd.read_csv(file_path)
        if "date" not in df.columns:
            raise ValueError(f"File '{file_path}' does not contain a 'date' column.")

        rename_mapping = get_rename_mapping(file_path.name, df.columns)
        df = df.rename(columns=rename_mapping)
        df["date"] = _parse_dates(df["date"], file_path)

        if df["date"].duplicated().any():
            duplicate_examples = (
                df.loc[df["date"].duplicated(keep=False), "date"].head(5).tolist()
            )
            raise ValueError(
                f"File '{file_path}' contains duplicate dates. "
                f"Examples: {duplicate_examples}"
            )

        dataset_key = file_path.stem
        if dataset_key in datasets:
            raise ValueError(
                f"Multiple CSV files share the same filename stem: '{dataset_key}'."
            )
        datasets[dataset_key] = df.sort_values("date").reset_index(drop=True)

    return datasets


def merge_datasets(datasets):
    """Outer-merge datasets on date while enforcing one-to-one date alignment."""
    if not datasets:
        raise ValueError("No datasets provided for merging.")

    merged_df = None
    for dataset_name, df in datasets.items():
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Dataset '{dataset_name}' must be a pandas DataFrame.")
        if "date" not in df.columns:
            raise ValueError(
                f"Dataset '{dataset_name}' does not contain a date column."
            )
        if df["date"].isna().any():
            raise ValueError(f"Dataset '{dataset_name}' contains missing dates.")
        if df["date"].duplicated().any():
            raise ValueError(
                f"Dataset '{dataset_name}' contains duplicate dates."
            )

        if merged_df is None:
            merged_df = df.copy()
            continue

        overlapping_columns = (
            set(merged_df.columns) & set(df.columns)
        ) - {"date"}
        if overlapping_columns:
            raise ValueError(
                f"Duplicate columns found in '{dataset_name}': "
                f"{sorted(overlapping_columns)}"
            )

        merged_df = pd.merge(
            merged_df,
            df,
            on="date",
            how="outer",
            validate="one_to_one",
        )

    return merged_df.sort_values("date").reset_index(drop=True)
