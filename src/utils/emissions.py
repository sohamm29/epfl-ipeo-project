"""Helpers for logging training compute and CO2eq emissions to COST.md."""

from pathlib import Path
from typing import Any

from loguru import logger

DEFAULT_COST_PATH = Path(__file__).resolve().parents[2] / "COST.md"


def log_emissions(
    tracker: Any,
    history: dict[str, list[float]],
    run_timestamp: str,
    cost_path: str | Path = DEFAULT_COST_PATH,
) -> None:
    """Log one run's compute/CO2eq summary and update ``COST.md``."""
    path = Path(cost_path)
    data = tracker.final_emissions_data
    model = data.project_name
    epochs = len(history["epoch_time_s"])
    duration_s = sum(history["epoch_time_s"])
    hardware = data.gpu_model or data.cpu_model

    logger.info(f"Compute Summary ({model}) | hardware={hardware} | region={data.country_name}")

    lines = path.read_text(encoding="utf-8").splitlines()
    header, data_rows = lines[:6], lines[6:-1]

    new_row = (
        f"| {run_timestamp} | {model} | {epochs} | {hardware} | "
        f"{duration_s:.1f} | {data.energy_consumed:.4f} | {data.emissions:.4f} |"
    )
    # checks if accidental duplicate run triggered, do not log
    if run_timestamp not in {row.split("|")[1].strip() for row in data_rows}:
        data_rows.append(new_row)

    rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in data_rows]
    total_epochs = sum(int(r[2]) for r in rows if r[2] != "N/A")
    total_duration_s = sum(float(r[4]) for r in rows if r[4] != "N/A")
    total_energy_kwh = sum(float(r[5]) for r in rows if r[5] != "N/A")
    total_co2_kg = sum(float(r[6]) for r in rows if r[6] != "N/A")

    runs = len(rows)
    total_row = (
        f"| **Total ({runs} run(s))** | — | **{total_epochs}** | — | "
        f"**{total_duration_s:.1f}** | **{total_energy_kwh:.4f}** | **{total_co2_kg:.4f}** |"
    )
    path.write_text("\n".join([*header, *data_rows, total_row]) + "\n", encoding="utf-8")

    logger.info(
        f"Cumulative Cost ({path.name}) | runs={runs} | epochs={total_epochs} | "
        f"Duration={total_duration_s:.1f}s | Energy={total_energy_kwh:.4f} kWh | "
        f"CO2eq={total_co2_kg:.4f} kg"
    )
