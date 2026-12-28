# DP-CRGC

This repository provides standalone implementations of
the two core algorithms of DP-CRGC.

## Core Algorithms

- RCS: Reliability-based clustered client sampling.
- G2: Group-wise dynamic clipping.

## Implementation

The `DP_CRGC_core.py` file includes client clustering,
quota allocation, client scoring and selection,
update-norm grouping, and dynamic clipping parameter
adjustment.

All algorithmic hyperparameters are supplied through
configurable interfaces.

## Requirements

- Python >= 3.10
- NumPy >= 1.22

## Scope

The provided implementation focuses on the core
algorithms rather than the complete experimental
training pipeline. It accepts externally privatized
metadata and training statistics and does not perform
local DP-SGD or privacy accounting.
