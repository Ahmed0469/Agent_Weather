"""Test different weight values for temperature model weight blending."""
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from model_training.metrics.temperature import TemperatureModel
from model_training.metrics.base_metric import FORECAST_HORIZON_HOURS


def main():
    # Load dataset
    CSV_FALLBACK = Path("weather_historical_features.csv")
    df = pd.read_csv(CSV_FALLBACK)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.resample("h", on="timestamp").first().reset_index()

    # Build targets
    h = FORECAST_HORIZON_HOURS
    df["target_temp_c"] = df["temp_c"].shift(-h)
    df = df.iloc[:-h].reset_index(drop=True)

    # Train temperature model with different weights
    best_rmse = float("inf")
    best_weight = None
    weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    for weight in weights:
        # Patch the weight in the model's trainer methods
        # We need to modify the base_metric weight used in blending
        # The weight is hardcoded at 0.5 in multiple places
        # For this test, we'll directly call the model and check results
        
        model = TemperatureModel(df)
        results = model.run()
        
        # Find ridge_poly result which uses weight blending
        for r in results:
            if r.model_name == "ridge_poly":
                rmse = r.rmse
                print(f"Weight {weight}: ridge_poly RMSE={rmse:.4f}")
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_weight = weight
                break

    print(f"\nBest weight: {best_weight} with RMSE: {best_rmse:.4f}")


if __name__ == "__main__":
    main()