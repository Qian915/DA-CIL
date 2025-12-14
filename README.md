# DA-CIL: Drift-Adaptive Class Incremental Learning for Dynamic Processes

This repository contains the implementation of Drift-Adaptive Class Incremental Learning (DA-CIL). DA-CIL is designed to handle dynamic business processes through a combination of concept drift detection, data augmentation, and class incremental learning techniques.

## Overview

DA-CIL addresses the challenge of next activity prediction in dynamic business processes where:
- New activities may appear over time
- Activity orders may change

The approach combines:
- Concept drift detection using prototype-based distance metrics
- Data augmentation for handling drifting activities
- Class incremental learning with feature-level knowledge distillation to prevent catastrophic forgetting

## Getting Started

### Prerequisites

- Python 3.7+
- PyTorch
- pandas
- numpy
- scikit-learn

### Virtual Environment

Create a virtual environment and activate it:

```bash
python -m venv venv
source venv/bin/activate
```

### Installation

Install the required dependencies in venv:

```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Data Processing

First, process the raw event logs to create prefixes for training and testing:

```bash
python data_processing.py --dataset Sepsis
```

You can specify a different dataset using the `--dataset` parameter. The script will:
- Load the raw event log
- Create prefixes for next activity prediction
- Save the processed data to `./data/{dataset}/processed/prefixes.csv`

### Step 2: Run DA-CIL

After processing the data, run the DA-CIL algorithm for incremental learning and prediction:

```bash
python DA-CIL.py --dataset Sepsis
```

This will:
1. Load the processed data
2. Train an initial model on the training set
3. Process test batches incrementally
4. Detect concept drift
5. Generate augmented samples for drifting activities
6. Update the model
7. Update the detector
For advanced usage, see the full parameter list in `DA-CIL.py`.

## Project Structure

```
.
├── DA-CIL.py                  # Main algorithm implementation
├── data_processing.py         # Data preprocessing
├── requirements.txt           # Python dependencies
├── lib/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── IncrementalDataLoader.py  # Data loader
│   │   └── processor.py              # Log processing
│   ├── model/
│   │   ├── __init__.py
│   │   ├── CIL_model.py              # Model architecture
│   │   └── model_learning.py         # Model learning functions
│   └── utils/
│       ├── CDD.py                    # Concept Drift Detection
│       └── DA.py                     # Data Augmentation
└── data/                      # Datasets
```

## License

LGPL-3.0 license 