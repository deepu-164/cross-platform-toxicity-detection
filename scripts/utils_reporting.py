import csv
from pathlib import Path
import matplotlib.pyplot as plt


def save_csv(rows, headers, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def plot_bar(labels, values, title, out_path):
    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel("Score")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_pie(labels, values, title, out_path):
    plt.figure(figsize=(6, 6))
    plt.pie(values, labels=labels, autopct="%1.1f%%")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
