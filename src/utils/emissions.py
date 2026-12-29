"""Helpers for logging training compute and CO2eq emissions to COST.md."""

from datetime import datetime
from pathlib import Path
from typing import Any

COST_HEADER = (
    "# Training Compute & Carbon Cost Log\n\n"
    "Automatically updated at the end of `src/report.ipynb`.\n\n"
    "| Timestamp | Epochs | Hardware | Duration (s) | Energy (kWh) | CO2eq (kg) |\n"
    "| --- | --- | --- | --- | --- | --- |\n"
)


def log_training_cost(
    cost_path: str | Path,
    tracker: Any,
    history: dict[str, list[float]],
    run_timestamp: str | None = None,
) -> dict[str, int | float]:
    """
    Append one training run's compute and CO2eq cost to ``COST.md``, update the
    ``**Total**`` summary row, and return cumulative totals across all logged runs.
    """
    path = Path(cost_path)
    timestamp = run_timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    emissions_data = getattr(tracker, "final_emissions_data", None)

    epoch_times = history.get("epoch_time_s", [])
    epochs = len(epoch_times)
    duration_s = sum(epoch_times) if epoch_times else float(getattr(emissions_data, "duration", 0.0) or 0.0)

    if emissions_data is None:
        hardware = "N/A"
        energy_str = "N/A"
        co2_str = "N/A"
    else:
        hardware = str(emissions_data.gpu_model or emissions_data.cpu_model or "Unknown").replace("|", "/")
        energy_str = f"{emissions_data.energy_consumed:.4f}"
        co2_str = f"{emissions_data.emissions:.4f}"

    new_row = f"| {timestamp} | {epochs} | {hardware} | {duration_s:.1f} | {energy_str} | {co2_str} |"

    data_rows: list[str] = []
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line.startswith("|"):
                continue
            if line.startswith("| Timestamp |") or line.startswith("| ---") or line.startswith("| **Total"):
                continue
            data_rows.append(line)

    existing_timestamps = {row.strip("|").split("|")[0].strip() for row in data_rows}
    if timestamp not in existing_timestamps:
        data_rows.append(new_row)

    total_epochs = 0
    total_duration_s = 0.0
    total_energy_kwh = 0.0
    total_co2_kg = 0.0
    for row in data_rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        if len(cells) < 6:
            continue
        for idx, target in ((1, "epochs"), (3, "duration"), (4, "energy"), (5, "co2")):
            try:
                val = float(cells[idx])
            except ValueError:
                continue
            if target == "epochs":
                total_epochs += int(val)
            elif target == "duration":
                total_duration_s += val
            elif target == "energy":
                total_energy_kwh += val
            elif target == "co2":
                total_co2_kg += val

    runs = len(data_rows)
    total_row = (
        f"| **Total ({runs} run(s))** | **{total_epochs}** | — | "
        f"**{total_duration_s:.1f}** | **{total_energy_kwh:.4f}** | **{total_co2_kg:.4f}** |"
    )

    lines = [COST_HEADER.rstrip("\n"), *data_rows, total_row]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "runs": runs,
        "epochs": total_epochs,
        "duration_s": total_duration_s,
        "energy_kwh": total_energy_kwh,
        "co2_kg": total_co2_kg,
    }
