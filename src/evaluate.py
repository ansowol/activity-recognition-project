import numpy as np 
import os
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from preprocess import preprocess_data

def evaluation(model):

    # Load test sequence (mixed activities)
    X_test = preprocess_data('data/Mix.txt')
    T = len(X_test)
    
    y_true = np.zeros(T, dtype=int)
    
    # Mapping exact labels 
    y_true[0:70]       = 0  
    y_true[70:290]     = 1  
    y_true[290:520]    = 0  
    y_true[520:760]    = 2  
    y_true[760:1040]   = 1  
    y_true[1040:1350]  = 2  
    y_true[1350:1550]  = 0  
    y_true[1550:T]     = 1  

    # Predict hidden states using trained model
    y_pred = model.predict(X_test)[:T]

    # Generate metrics
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=['Standing', 'Walking', 'Running'])

    print('Accuracy:', acc)
    print('\nConfusion Matrix:\n', cm)
    print('\nClassification Report:\n', report)

    # Write results to a file 
    os.makedirs("results", exist_ok=True)
    with open("results/model_performance.txt", "w") as f:
        f.write(f"Accuracy: {acc}\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Classification Report:\n{report}\n")
        
    print("\n>>> Saved results to results/model_performance.txt!")

if __name__== "__main__": 
    evaluation()