"""
Session 04 – Pipeline Runner
Orchestrates: ingest → preprocess → train → evaluate
"""

from data_ingestion import ingest_data
from pre_processing import preprocess
from train import train
from evaluation import evaluate
from feat_eng import feature_engineering
import pandas as pd
ACCURACY_THRESHOLD = 0.6


def run_pipeline():
    print("=" * 50)
    print("Step 1: Data Ingestion")
    ingest_data()

    print("\nStep 2: Feature Engineering")
    
    df = pd.read_csv("ingested/train.csv")
    df = feature_engineering(df)

    print("\nStep 3: Preprocessing")
    train_prepro, test_prepro = preprocess(df, True)

    print("\nStep 4: Training")
    run_id = train(train_prepro)

    print("\nStep 5: Evaluation")
    accuracy, precision, recall = evaluate(test_prepro, run_id)

    print("\n" + "=" * 50)
    if accuracy >= ACCURACY_THRESHOLD:
        print(f"Model APPROVED for deployment (accuracy={accuracy:.3f})")
    else:
        print(f"Model REJECTED (accuracy={accuracy:.3f} < threshold={ACCURACY_THRESHOLD})")


if __name__ == "__main__":
    run_pipeline()
