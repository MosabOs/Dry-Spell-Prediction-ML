import numpy as np
import pandas as pd


def _validate_temporal_frame(df, required_columns, function_name):
    """Validate the shared DataFrame and temporal assumptions."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{function_name}: df must be a pandas DataFrame.")
    if "date" not in df.columns:
        raise ValueError(f"{function_name}: required column 'date' is missing.")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise TypeError(
            f"{function_name}: 'date' must have a pandas datetime dtype. "
            "Parse it with pd.to_datetime before feature engineering."
        )
    if df["date"].isna().any():
        raise ValueError(f"{function_name}: 'date' contains missing values.")
    if df["date"].duplicated().any():
        raise ValueError(f"{function_name}: duplicate dates are not supported.")
    if not df["date"].is_monotonic_increasing:
        raise ValueError(
            f"{function_name}: rows must be sorted by date in ascending order."
        )

    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            f"{function_name}: missing required column(s): {missing_columns}"
        )


def _validate_positive_integers(values, parameter_name):
    values = tuple(values)
    if not values:
        raise ValueError(f"{parameter_name} must contain at least one value.")
    if any(not isinstance(value, (int, np.integer)) or value <= 0 for value in values):
        raise ValueError(f"All values in {parameter_name} must be positive integers.")
    return values


def add_lag_and_rolling_features(df, features, lags=(1, 3, 7), windows=(7, 14)):
    """
    Generate lag and rolling-mean features from previous observations.

    Calculations are grouped by calendar year. Lags and rolling windows count
    observations, not guaranteed calendar days; missing dates therefore affect
    the elapsed time represented by a lag/window. Rolling calculations exclude
    the current row by shifting the series before applying the rolling window.
    """
    features = list(features)
    lags = _validate_positive_integers(lags, "lags")
    windows = _validate_positive_integers(windows, "windows")
    _validate_temporal_frame(df, features, "add_lag_and_rolling_features")

    data = df.copy()
    year_groups = data["date"].dt.year

    for feature in features:
        for lag in lags:
            data[f"{feature}_lag_{lag}"] = (
                data.groupby(year_groups, sort=False)[feature].shift(lag)
            )
        for window in windows:
            data[f"{feature}_rolling_mean_{window}"] = (
                data.groupby(year_groups, sort=False)[feature]
                .transform(
                    lambda series: series.shift(1).rolling(
                        window=window, min_periods=window
                    ).mean()
                )
            )
    return data


def add_calendar_features(df):
    """Generate calendar features using the existing 365.25-day cycle."""
    _validate_temporal_frame(df, [], "add_calendar_features")
    data = df.copy()
    day_of_year = data["date"].dt.day_of_year

    data["month"] = data["date"].dt.month
    data["day_of_year"] = day_of_year
    data["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    data["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return data


def add_domain_informed_features(df):
    """
    Generate domain-informed climate features.

    Seven-step differences use previous observations within the same calendar
    year; they do not guarantee an exact seven-calendar-day interval.
    """
    required = [
        "5cm_soli_moist",
        "potential_water_deficit",
        "max_temp",
        "mean_dew_point_temp",
        "sst_indian_ocean_mean_temperature_celsius",
        "sst_cameroon_mean_temperature_celsius",
    ]
    _validate_temporal_frame(df, required, "add_domain_informed_features")

    data = df.copy()
    year_groups = data["date"].dt.year
    data["soil_moisture_change_7d"] = (
        data.groupby(year_groups, sort=False)["5cm_soli_moist"].diff(7)
    )
    data["water_deficit_change_7d"] = (
        data.groupby(year_groups, sort=False)["potential_water_deficit"].diff(7)
    )
    data["temperature_dewpoint_spread"] = (
        data["max_temp"] - data["mean_dew_point_temp"]
    )
    data["sst_indian_cameroon_contrast"] = (
        data["sst_indian_ocean_mean_temperature_celsius"]
        - data["sst_cameroon_mean_temperature_celsius"]
    )
    return data


def add_rolling_variability_features(
    df,
    features=(
        "5cm_soli_moist",
        "potential_water_deficit",
        "vapor_pressure_deficit",
    ),
    windows=(7, 14),
):
    """
    Generate rolling standard-deviation features from previous observations.

    Calculations are grouped by calendar year and exclude the current row.
    Window sizes count observations, not guaranteed calendar days.
    """
    features = list(features)
    windows = _validate_positive_integers(windows, "windows")
    _validate_temporal_frame(df, features, "add_rolling_variability_features")

    data = df.copy()
    year_groups = data["date"].dt.year
    for feature in features:
        for window in windows:
            feature_name = f"{feature}_rolling_std_{window}"
            data[feature_name] = (
                data.groupby(year_groups, sort=False)[feature]
                .transform(
                    lambda series: series.shift(1).rolling(
                        window=window, min_periods=window
                    ).std()
                )
            )
    return data


def add_additional_climate_indicators(df):
    """Generate climate-stress interaction indicators from existing features."""
    required = [
        "vapor_pressure_deficit",
        "potential_water_deficit",
        "5cm_soli_moist",
        "temperature_dewpoint_spread",
    ]
    _validate_temporal_frame(df, required, "add_additional_climate_indicators")

    data = df.copy()
    data["atmospheric_moisture_stress"] = (
        data["vapor_pressure_deficit"] * data["potential_water_deficit"]
    )
    data["soil_atmosphere_stress"] = (
        data["5cm_soli_moist"] * data["vapor_pressure_deficit"]
    )
    data["thermal_atmospheric_stress"] = (
        data["temperature_dewpoint_spread"] * data["vapor_pressure_deficit"]
    )
    return data
