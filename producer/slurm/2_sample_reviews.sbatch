#!/bin/bash

# Generate both cluster and row samples directly:
#   cd <DSR root>/producer
#   bash slurm/2_sample_reviews.sbatch
# Optional method override:
#   bash slurm/2_sample_reviews.sbatch --methods cluster
#   bash slurm/2_sample_reviews.sbatch --methods row

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
FRAMEWORK_DIR="$(cd "${PROJECT_DIR}/.." && pwd)"

# Load the existing DSR environment and shared cache locations.
# shellcheck disable=SC1091
source "${FRAMEWORK_DIR}/common_env.sh"

SAMPLING_SCRIPT="${PROJECT_DIR}/preprocess/2_sample_reviews.py"
OUTPUT_DIR="${PROJECT_DIR}/dataset"
AMAZON_CSV="${OUTPUT_DIR}/FlockMTL_amazon.csv"
MOVIE_CSV="${OUTPUT_DIR}/SemBench_movie.csv"

for input_csv in "${AMAZON_CSV}" "${MOVIE_CSV}"; do
  if [[ ! -f "${input_csv}" ]]; then
    echo "Missing preprocessed dataset: ${input_csv}" >&2
    echo "Run bash slurm/1_preprocess_reviews.sbatch first." >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_DIR}"

cd "${PROJECT_DIR}"

"${PYTHON_BIN}" "${SAMPLING_SCRIPT}" \
  --amazon-csv "${AMAZON_CSV}" \
  --movie-csv "${MOVIE_CSV}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
