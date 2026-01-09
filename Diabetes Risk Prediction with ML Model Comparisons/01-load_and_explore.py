import pandas as pd  # Import pandas for data manipulation and analysis
import numpy as np  # Import numpy for numerical operations
import matplotlib.pyplot as plt  # Import matplotlib for plotting graphs
import seaborn as sns  # Import seaborn for advanced data visualization

def plot_correlation_heatmap(df: pd.DataFrame) -> None:  # Define function to plot correlation heatmap
    corr_matrix = df.corr(numeric_only=True)  # Compute correlation matrix using only numeric columns
    plt.figure(figsize=(10, 8))  # Create a figure with size 10x8
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)  # Plot heatmap with annotations and styling
    plt.title("Correlation of Features")  # Set plot title
    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.show()  # Display the plot

def main(csv_path: str) -> None:  # Define main function that accepts CSV path
    df = pd.read_csv(csv_path)  # Load dataset from given CSV file path

    print(f"Shape: {df.shape}")  # Print number of rows and columns
    print(f"Columns: {df.columns}")  # Print dataset column names
    print(f"Info: {df.info()}")  # Print dataset info including dtypes and memory usage
    print(f"Describe: {df.describe().T}")  # Print transposed descriptive statistics for numeric columns

    plot_correlation_heatmap(df)  # Call correlation heatmap plotting function

if __name__ == "__main__":  # If this file is executed directly
    main("diabetes.csv")  # Run main function with diabetes.csv as input
