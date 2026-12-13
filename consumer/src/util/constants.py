"""Shared consumer constants."""

from pathlib import Path


##### Paths #####
CONSUMER_ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK_ROOT = CONSUMER_ROOT.parent

# Consumer source inputs are staged under the producer component.
INPUT_ROOT = FRAMEWORK_ROOT / "producer" / "example"
DATA_DIR = INPUT_ROOT / "data"

OUTPUT_DIR = CONSUMER_ROOT / "outputs"



##### Reproducibility #####
SEED = 42



##### Cost #####
# gpt-4o-mini prices in USD per token, used when a cost is measured in money.
OPENAI_DEFAULT_COST_PER_TOKENS = 0.15 * 1e-6
OPENAI_DEFAULT_COST_PER_COMPLETION_TOKENS = 0.60 * 1e-6



##### Core8 settings #####
CASCADE_SIZES = (2, 3, 4)
DEFAULT_CORE8_CSV = DATA_DIR / "movie_core8.csv"

COST_INPUT_CORE8 = {
    "P1": 4.0, "P2": 8.0, "P3": 6.0, "P4": 2.0,
    "P5": 5.0, "P6": 1.0, "P7": 3.0, "P8": 7.0,
}


##### Cascade enumeration and rerun settings #####
R1_CASCADE_PROFILE_CSV = "R1_cascade_profile.csv"
R1_ORDER_PROFILE_CSV = "R1_order_profile.csv"
R2_SHUFFLE_SUMMARY_CSV = "R2_shuffle_null_target.csv"
R2_SHUFFLE_DRAWS_CSV = "R2_shuffle_null_target_draws.csv"
R2_METADATA_JSON = "R2_correlation_metadata.json"
R3_BOOTSTRAP_RESULTS_CSV = "R3_bootstrap_results.csv"
R3_METADATA_JSON = "R3_robustness_metadata.json"
R4_SIGMA_PERTURB_DRAWS_CSV = "R4_sigma_perturb_draws.csv"
R4_SIGMA_PERTURB_SUMMARY_CSV = "R4_sigma_perturb_summary.csv"
R4_SIGMA_PERTURB_METADATA_JSON = "R4_sigma_perturb_metadata.json"
R5_COST_PERTURB_DRAWS_CSV = "R5_cost_perturb_draws.csv"
R5_COST_PERTURB_SUMMARY_CSV = "R5_cost_perturb_summary.csv"
R5_COST_PERTURB_METADATA_JSON = "R5_cost_perturb_metadata.json"
