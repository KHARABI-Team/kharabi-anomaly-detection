"""One palette for every chart, PDF and app view (validated reference palette, dataviz method)."""
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"          # categorical slots 1-3 (all-pairs safe)
GOOD, WARNING, SERIOUS, CRITICAL = "#0ca30c", "#fab219", "#ec835a", "#d03b3b"  # status, always with a label
SEVERITY_COLOR = {"None": GOOD, "Low": WARNING, "Medium": SERIOUS, "High": CRITICAL}
DECISION_COLOR = {"NORMAL": GOOD, "ANOMALY": CRITICAL}
