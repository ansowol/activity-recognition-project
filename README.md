# Activity Recognition using Hidden Markov Models

## Overview

This project implements a Gaussian Hidden Markov Model (HMM) for activity recognition using smartphone accelerometer data.

The model classifies three activities:

- Standing
- Walking
- Running

Sensor recordings are preprocessed and used to train a 3-state Gaussian HMM. The trained model predicts the most likely activity sequence for unseen data using the Viterbi algorithm.

---

## Project Structure

activity-recognition-project/

├── data/  
│   ├── Stand.txt  
│   ├── Walk.txt  
│   ├── Run.txt  
│   └── Mix.txt  

├── results/  
│   ├── model_performance.txt  
│   ├── baseline_signals.png  
│   ├── hmm_predictions.png  
│   └── confusion_matrix.png  

└── src/  
    ├── main.py  
    ├── preprocess.py  
    ├── hmm_model.py  
    ├── train.py  
    ├── evaluate.py  
    └── plots.py  

---

## Installation

Install required libraries:

```bash
pip install numpy scipy scikit-learn matplotlib
```

---

## Running the Project

Run the full pipeline with:

```bash
python src/main.py
```

The program will:

1. Load accelerometer recordings
2. Preprocess sensor data
3. Train the Gaussian HMM
4. Predict activity states
5. Evaluate model performance
6. Save plots and results

---

## Data Preprocessing

The preprocessing pipeline includes:

- Timestamp removal
- Noise trimming
- Moving average smoothing
- Feature extraction

Extracted features:

- Signal magnitude
- Rolling standard deviation

Magnitude is computed as:

```text
sqrt(x² + y² + z²)
```

These features help separate low-motion and high-motion activities.

---

## Hidden Markov Model

The system uses a 3-state Gaussian HMM where each hidden state represents one activity.

### Training

The model is trained using:

- Semi-supervised initialization
- Expectation-Maximization (EM) algorithm 

Balanced activity recordings are used to initialize Gaussian parameters before iterative refinement.

### Prediction

The Viterbi algorithm is used to estimate the most likely sequence of hidden activity states.

---

## Evaluation

Evaluation is performed on the mixed activity recording (`Mix.txt`).

Metrics include:

- Accuracy
- Confusion Matrix
- Precision / Recall / F1-score

Results are saved to:

```text
results/model_performance.txt
```

---

## Dependencies

- numpy
- scipy
- scikit-learn
- matplotlib

---

## Reproducibility

To reproduce the results:

```bash
python src/main.py
```

Make sure all `.txt` files are placed inside the `data/` folder.