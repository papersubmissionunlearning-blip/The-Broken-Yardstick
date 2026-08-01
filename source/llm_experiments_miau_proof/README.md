# LLM MIAU Proof-of-Concept Experiments

This repository contains the code and results for the LLM proof-of-concept experiment evaluating the MIAU (Membership Inference Attack Unlearning) diagnostic framework on Large Language Models.

## Overview

We evaluate whether the MIA failure modes documented in vision classification settings generalize to LLM unlearning, using:
- **Dataset:** TOFU (Task of Fictitious Unlearning) benchmark
- **Model:** Phi-1.5 (1.3B parameters) via `locuslab/tofu_ft_phi-1.5`
- **Unlearning Method:** DualOptim+ with ME+GD loss and `dual_adam_plus` optimizer
- **MIA Signal:** Per-token negative log-likelihood (loss)

## Requirements

```bash
pip install -r requirements.txt
```

**Note:** The DualOptim+ repository should be cloned to `DualOptimPlus/` for data loading:
```bash
git clone https://github.com/CityU-MLO/DualOptimPlus.git
```

## Running the Experiment

```bash
python full_llm_miau_experiment.py
```

The experiment will:
1. Load TOFU forget/retain/test data
2. Compute baseline MIA scores on pre-finetuned model
3. Run graded retraining at 0%, 25%, 50%, 75%, 100% forget removal
4. Apply DualOptim+ unlearning (ME+GD)
5. Compute MIAU scores for all conditions
6. Generate results table

## Configuration

Key parameters in `full_llm_miau_experiment.py`:
- `max_forget_samples`: 15 (forget set size)
- `max_retain_samples`: 40 (retain set size)
- `max_test_samples`: 30 (test set size)
- `num_seeds`: 3 (random seeds for reproducibility)
- `graded_levels`: [0.0, 0.25, 0.5, 0.75, 1.0]

## Results

Results are saved to:
- `results/partial_results.json` - Checkpoint data (allows resuming)
- `results/final_results_*.json` - Complete results with timestamps


## File Structure

```
llm_experiments_miau_proof/
├── full_llm_miau_experiment.py   # Main experiment script
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── APPENDIX_B_LLM_PROOF_OF_CONCEPT.md  # Methodology documentation
├── results/
│   ├── partial_results.json      # Checkpoint data
│   └── final_results_*.json      # Final results
└── logs/
    ├── experiment.log            # Detailed logs
    └── *.txt                     # Console output logs
```

## Citation

If you use this code, please cite:
- The MIAU paper (main work)
- TOFU benchmark: Maini et al., 2024
- DualOptim+: Zhong et al., 2026

## License

MIT License
