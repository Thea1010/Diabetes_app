import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
df = pd.read_csv("Diabetes_cleaned_data.csv", index_col=False))
    df = pd.read_csv("your_training_data.csv", index_col=False)
    df = df.loc[:, df.columns != 'Unnamed: 0']  # Just in case

    # Split into features and target
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    # Train and save the model
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    joblib.dump(model, "diabetes_app_n.pkl")
    print("Model saved successfully")


    # import pandas as pd
    # from sklearn.ensemble import RandomForestClassifier


    # import joblib

    # # Load the dataset
    # data = "Diabetes_cleaned_data.csv"
    # df = pd.read_csv(data)
    # # df

    # # split the dataset into X and y
    # X = df.drop('Outcome', axis=1)
    # y = df['Outcome']

    # # Train the model
    # model = RandomForestClassifier()

    # model.fit(X, y)
    # # save the model
    # joblib.dump(model, 'diabetes_app_n.pkl')
    # print("The model is saved successfully")
