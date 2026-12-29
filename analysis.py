
import pandas as pd
import matplotlib.pyplot as plt
import csv

# 1. Load datasets
dholuo = pd.read_csv(
    "Dholuo-Kiswahili-Parallel-Corpus.csv",
    header=None
)

kalenjin = pd.read_csv(
    "Kalenjin-Kiswahili-Parallel-Corpus.csv",
    encoding="cp1252"
)

kidawida = pd.read_csv(
    "Kidaw'ida-Kiswahili-Parallel-Corpus.csv",
    encoding="cp1252"
)

datasets = {
    "Dholuo": dholuo,
    "Kalenjin": kalenjin,
    "Kidaw'ida": kidawida
}


# 2. Dataset overview
for name, df in datasets.items():
    print(f"\n{name}")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head())


# 3. Investigate Dholuo CSV formatting
print("\nDholuo non-empty values per column:")
print(dholuo.notna().sum())

print("\nInspecting a Dholuo row with extra fields:")

with open(
    "Dholuo-Kiswahili-Parallel-Corpus.csv",
    "r",
    encoding="utf-8",
    newline=""
) as file:

    reader = csv.reader(file)

    for i, row in enumerate(reader):
        if i == 5131:
            print("Number of fields:", len(row))

            for column, value in enumerate(row):
                print(f"Column {column}: {value}")

            break


# 4. Missing values and incomplete translation pairs
for name, df in datasets.items():
    language_1 = df.iloc[:, 0]
    kiswahili = df.iloc[:, 1]

    empty_first = (
        language_1.isna() |
        language_1.astype(str).str.strip().eq("")
    )

    empty_second = (
        kiswahili.isna() |
        kiswahili.astype(str).str.strip().eq("")
    )

    print(f"\n{name}")
    print("Missing values per column:")
    print(df.isna().sum())

    print("Rows missing first language:", empty_first.sum())
    print("Rows missing Kiswahili:", empty_second.sum())
    print("Rows missing both:", (empty_first & empty_second).sum())


# 5. Duplicate records
for name, df in datasets.items():
    print(f"\n{name}")
    print("Duplicate rows:", df.duplicated().sum())

    # Check duplicates in the first two language columns
    print(
        "Duplicate language pairs:",
        df.iloc[:, :2].duplicated().sum()
    )


# 6. Sentence length analysis
for name, df in datasets.items():
    print(f"\n{name}")

    for col in df.columns[:2]:
        text = df[col].dropna().astype(str)
        text = text[text.str.strip() != ""]

        lengths = text.str.split().str.len()

        print(f"\nColumn {col}")
        print("Average sentence length:", lengths.mean())
        print("Shortest sentence:", lengths.min(), "words")
        print("Longest sentence:", lengths.max(), "words")


# 7. Sentence length distribution histograms
for name, df in datasets.items():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for i, col in enumerate(df.columns[:2]):
        text = df[col].dropna().astype(str)
        text = text[text.str.strip() != ""]

        lengths = text.str.split().str.len()

        axes[i].hist(
            lengths,
            bins=20,
            edgecolor="black"
        )

        axes[i].set_title(f"{col} Sentence Lengths")
        axes[i].set_xlabel("Number of words")
        axes[i].set_ylabel("Number of records")

    fig.suptitle(f"{name} Sentence Length Distribution")
    plt.tight_layout()
    plt.show()
