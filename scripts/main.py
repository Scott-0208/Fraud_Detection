import pandas as pd
from sklearn.model_selection import train_test_split
from train_test import train, test
import logging
import sys

def setup_logging():
    """Set up logging to file and console."""
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    logging.basicConfig(level=logging.INFO,
                        format=log_format,
                        handlers=[
                            logging.FileHandler("training.log"),
                            logging.StreamHandler(sys.stdout)
                        ])
def main(args): 
    setup_logging()
    logging.info(f"Starting training process with method: {args.method}")
    random_seed = 42
    # Load the dataset
    df = pd.read_csv('./Data/hw1_creditcard_dataset.csv')
    # Data splitting, training set and test set
    X = df.drop(columns=['Class', 'id'])
    y = df['Class']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_seed)
    # Save training set and test set
    # X_train.to_csv('./Data/X_train.csv', index=False)
    # y_train.to_csv('./Data/y_train.csv', index=False)
    # X_test.to_csv('./Data/X_test.csv', index=False)
    # y_test.to_csv('./Data/y_test.csv', index=False)

    # import the training set
    # X_train = pd.read_csv('./Data/X_train.csv')
    # y_train = pd.read_csv('./Data/y_train.csv')

    # Train the model with the training set and get the saved model path
    model_path = train(args.method, X_train, y_train)
    # print(f'Trained model saved to: {model_path}')
    logging.info(f"Model trained and saved to: {model_path}")

    # Import the test set
    # X_test = pd.read_csv('./Data/X_test.csv')
    # y_test = pd.read_csv('./Data/y_test.csv')

    # Import the models
    
    # Test the model with the test set (use the model we just saved)
    results = test(X_test, y_test, model_path=model_path)
    logging.info('Test results:')
    logging.info(results['metrics'])
    # print('Test results:')
    # print(results['metrics'])

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Use which method to train the model")
    parser.add_argument('--method', type=str, default='lr', help='method to use, i.e., LR, DNN, RF, etc.')
    args = parser.parse_args()
    main(args)
