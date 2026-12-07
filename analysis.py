from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "data" / "task1_marketplace_delivery_sla_raw.csv"
OUTPUT_DIR = ROOT / "outputs"
REPORT_MONTH = pd.Period("2026-05", freq="M")
DATE_COLUMNS = ["order_date", "shipped_at", "delivered_at", "updated_at"]
COURIER_NAMES = {
    "shipquick": "ShipQuick",
    "fastbee": "FastBee",
    "bluedart": "Blue Dart",
}


def load_orders(path: Path = INPUT_FILE) -> pd.DataFrame:
    """Load, normalize, and deduplicate order records."""
    orders = pd.read_csv(path)

    for column in DATE_COLUMNS:
        orders[column] = pd.to_datetime(
            orders[column], format="%d-%m-%y", errors="coerce"
        )

    orders["promised_days"] = pd.to_numeric(orders["promised_days"], errors="coerce")
    orders["order_status"] = orders["order_status"].str.strip().str.lower()
    orders["is_test_order"] = orders["is_test_order"].str.strip().str.lower()
    courier_key = (
        orders["courier"].str.strip().str.lower().str.replace(r"\s+", "", regex=True)
    )
    orders["courier"] = courier_key.map(COURIER_NAMES).fillna(orders["courier"].str.strip())

    orders = (
        orders.sort_values("updated_at", na_position="first", kind="stable")
        .drop_duplicates(subset="order_id", keep="last")
        .sort_values("order_id")
        .reset_index(drop=True)
    )

    orders["actual_transit_days"] = (orders["delivered_at"] - orders["shipped_at"]).dt.days
    valid_transit = orders["actual_transit_days"].notna() & orders["promised_days"].notna()
    orders["delivery_status"] = pd.Series(pd.NA, index=orders.index, dtype="string")
    orders.loc[valid_transit, "delivery_status"] = "Late"
    on_time = valid_transit & (orders["actual_transit_days"] <= orders["promised_days"])
    orders.loc[on_time, "delivery_status"] = "On Time"
    return orders


def add_eligibility(orders: pd.DataFrame) -> pd.DataFrame:
    """Flag eligible orders and retain a reason for each exclusion."""
    orders = orders.copy()
    delivered_in_month = orders["delivered_at"].dt.to_period("M") == REPORT_MONTH
    orders["eligible"] = (
        orders["order_status"].eq("delivered")
        & orders["is_test_order"].eq("no")
        & delivered_in_month
        & orders["actual_transit_days"].notna()
        & orders["promised_days"].gt(0)
        & orders["actual_transit_days"].ge(0)
    )

    orders["eligibility_reason"] = "Eligible"
    conditions = [
        orders["is_test_order"].eq("yes"),
        orders["order_status"].ne("delivered"),
        orders["delivered_at"].isna() | orders["shipped_at"].isna(),
        orders["delivered_at"].notna() & ~delivered_in_month,
        orders["promised_days"].isna() | orders["promised_days"].le(0),
        orders["actual_transit_days"].notna() & orders["actual_transit_days"].lt(0),
    ]
    reasons = [
        "Test order",
        "Not delivered",
        "Missing shipment or delivery date",
        "Delivered outside May 2026",
        "Invalid promised_days",
        "Negative transit duration",
    ]
    for condition, reason in zip(conditions, reasons):
        orders.loc[orders["eligibility_reason"].eq("Eligible") & condition, "eligibility_reason"] = reason
    return orders


def build_summary(eligible_orders: pd.DataFrame) -> pd.DataFrame:
    """Return courier-level eligible, on-time, and on-time-rate metrics."""
    summary = (
        eligible_orders.groupby("courier", as_index=False)
        .agg(
            eligible_orders=("order_id", "nunique"),
            on_time_orders=("delivery_status", lambda status: status.eq("On Time").sum()),
        )
        .sort_values("courier")
        .reset_index(drop=True)
    )
    summary["on_time_rate"] = (
        summary["on_time_orders"] / summary["eligible_orders"]
    ).round(2)
    return summary[["courier", "eligible_orders", "on_time_orders", "on_time_rate"]]


def create_charts(summary: pd.DataFrame, eligible_orders: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(8, 5))
    bar_colors = ["#168A72" if rate >= 0.8 else "#D66A45" for rate in summary["on_time_rate"]]
    bars = axis.bar(summary["courier"], summary["on_time_rate"] * 100, color=bar_colors)
    axis.bar_label(bars, labels=[f"{rate:.0%}" for rate in summary["on_time_rate"]], padding=4)
    axis.set_ylim(0, 115)
    axis.set_ylabel("On-time delivery rate (%)")
    axis.set_title("On-time delivery rate by courier | May 2026")
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "on_time_rate_by_courier.png", dpi=160)
    plt.close(fig)

    orders = eligible_orders.sort_values(["courier", "order_id"])
    positions = range(len(orders))
    width = 0.38
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        [position - width / 2 for position in positions],
        orders["promised_days"],
        width,
        label="Promised",
        color="#9AA6B2",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        orders["actual_transit_days"],
        width,
        label="Actual",
        color=["#168A72" if status == "On Time" else "#D66A45" for status in orders["delivery_status"]],
    )
    axis.set_xticks(list(positions), [f"{row.order_id}\n{row.courier}" for row in orders.itertuples()])
    axis.set_ylabel("Transit days")
    axis.set_title("Promised vs actual transit time for eligible orders")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "promised_vs_actual_days.png", dpi=160)
    plt.close(fig)


def main() -> None:
    orders = add_eligibility(load_orders())
    eligible_orders = orders.loc[orders["eligible"]].copy()
    summary = build_summary(eligible_orders)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "courier_summary.csv", index=False, float_format="%.2f")
    orders.to_csv(OUTPUT_DIR / "order_audit.csv", index=False)
    eligible_orders.to_csv(OUTPUT_DIR / "eligible_orders.csv", index=False)
    create_charts(summary, eligible_orders)

    print("Courier summary (May 2026):")
    print(summary.to_string(index=False, formatters={"on_time_rate": "{:.2f}".format}))
    print(f"\nUnique orders after deduplication: {len(orders)}")
    print(f"Eligible orders: {len(eligible_orders)}")
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
