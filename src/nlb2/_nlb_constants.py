"""Dataset and bin-size choices shared by the CLI and NLB loader."""

NLB_DATASETS: tuple[str, ...] = (
    "area2_bump",
    "mc_maze",
    "mc_maze_large",
    "mc_maze_medium",
    "mc_maze_small",
    "mc_rtt",
    "dmfc_rsg",
)
NLB_BIN_SIZES_MS: tuple[int, ...] = (5, 20)
