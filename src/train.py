import numpy as np
from preprocess import preprocess_data
from hmm_model import GaussianHMM

def train_model():

    # Load activity recordings 
    stand_data = preprocess_data('data/Stand.txt')
    walk_data  = preprocess_data('data/Walk.txt')
    run_data   = preprocess_data('data/Run.txt')
    X_mix      = preprocess_data('data/Mix.txt')

    # Balance all classes to same length 
    min_samples = min(len(stand_data), len(walk_data), len(run_data))
    
    stand_balanced = stand_data[:min_samples]
    walk_balanced  = walk_data[:min_samples]
    run_balanced   = run_data[:min_samples]

    # Initalize and train HMM
    model = GaussianHMM(n_states=3)

    model.fit(X_mix, stand_balanced, walk_balanced, run_balanced, max_iter=10)

    return model

if __name__ == "__main__":
    model = train_model()
    print("Training Complete!")