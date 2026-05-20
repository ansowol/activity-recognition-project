from train import train_model
from evaluate import evaluation

def main():

    print("Training model...")
    model = train_model()

    print("\nEvaluating model...")
    evaluation(model)

if __name__ == "__main__":
    main()