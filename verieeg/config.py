from __future__ import annotations

TAU = 0.5
TIME_TOL = 5.0
RHO_COV = 0.25
NARROW_SPAN_S = 25.0

WIN_S = 10.0
EPOCH_S = 30.0
MERGE_GAP_S = 10.0

M_CORROB = 2
CLUSTER_GAP_S = 20.0
RHO_DUR = 0.4
L_NATIVE_S = 15.0

COV_TARGET_M = 0.85
COV_TARGET_RHO_DUR = 0.80
M_GRID = (5, 4, 3, 2, 1)
RHO_DUR_GRID = (0.7, 0.6, 0.5, 0.4, 0.3)

VIEW_BUDGET_QUANTILE = 0.95
VIEW_PROB_MARGIN = 0.0

BETA_MAX_DECOYS = 6

SEED = 0
BOOTSTRAP_B = 5000
PERMUTATION_B = 20000

EVENT_VALUES = ("seizure", "slowing")
SLEEP_STAGES = ("w", "n1", "n2", "n3", "r")
TOOL_DIAGNOSIS = "normalAbnormalModel"
TOOL_EVENT = "slowSeizBckgModel"
TOOL_SLEEP = "sleepStageModel"

PROV_REAL = "real"
PROV_INJECTED = "injected"

MODELS = ("qwen-plus-2025-09-11", "qwen3-235b-a22b-instruct-2507", "gpt-4o-mini")
