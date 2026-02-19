from src.data_preprocessing import load_data, preprocess_data
from src.model_training import train_model
from src.predict import load_model, predict
from src.utils import plot_correlation 



def run():
    # Load Data
    df = load_data("data/telecom.csv")

    # Preprocess
    X, y = preprocess_data(df)

    # Prepare for visualization
    import pandas as pd
    df_processed = pd.concat([X, y], axis=1)

    # Plot
    plot_correlation(df_processed)

    # Train
    model = train_model(X, y)

    # Predict
    columns = X.columns
    sample = X.iloc[0].values
    result = predict(model, sample, columns)

    print("Sample Prediction:", result)




if __name__ == "__main__":
    run()