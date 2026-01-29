import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_distribution():
    # File paths
    input_csv = r"c:\Users\USER\Desktop\tutore\data\organized\train\train_labels_chexbert.csv"
    output_plot = "pathology_distribution.png"

    if not os.path.exists(input_csv):
        print(f"Error: File not found at {input_csv}")
        return

    print(f"Reading data from {input_csv}...")
    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # Define the classes to plot
    classes = [
        "Pneumonia", "Cardiomegaly", "Effusion", "Pneumothorax", 
        "Edema", "Atelectasis", "Fracture", "Nodule", "Normal"
    ]

    # Verify columns exist
    missing_cols = [c for c in classes if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in CSV: {missing_cols}")
        print(f"Available columns: {df.columns.tolist()}")
        return

    # Calculate sums
    counts = df[classes].sum().sort_values(ascending=False)
    total_samples = len(df)
    
    # Prepare data for plotting
    plot_data = pd.DataFrame({
        'Condition': counts.index,
        'Count': counts.values,
        'Percentage': (counts.values / total_samples) * 100
    })

    print("\nRole Distribution:")
    print(plot_data)

    # Plotting
    plt.figure(figsize=(12, 6))
    sns.set_theme(style="whitegrid")
    
    # Create bar plot
    ax = sns.barplot(x='Condition', y='Count', data=plot_data, palette="viridis")
    
    plt.title(f"Distribution of Extracted Pathology Labels (N={total_samples})", fontsize=16)
    plt.xlabel("Pathology Label", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=45)

    # Add annotations
    for i, p in enumerate(ax.patches):
        height = p.get_height()
        count = int(height)
        percentage = plot_data.iloc[i]['Percentage']
        ax.text(p.get_x() + p.get_width() / 2., height + 5,
                f'{count}\n({percentage:.1f}%)',
                ha="center", fontsize=10)

    plt.tight_layout()
    
    # Save plot
    try:
        plt.savefig(output_plot, dpi=300)
        print(f"\n[+] Plot saved successfully as '{output_plot}'")
    except Exception as e:
        print(f"Error saving plot: {e}")

if __name__ == "__main__":
    plot_distribution()
