"""
📊 Data Cleaning & Visualization Project
========================================
Author: Data Science Project
Description: Complete pipeline for cleaning raw data and visualizing insights
Libraries: Pandas, Matplotlib, Seaborn, NumPy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 150, "font.family": "DejaVu Sans"})

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Generate Raw (Messy) Dataset
# ─────────────────────────────────────────────
def generate_raw_dataset(seed=42):
    np.random.seed(seed)
    n = 300

    data = {
        "StudentID": [f"S{str(i).zfill(4)}" for i in range(1, n + 1)],
        "Name": [f"Student_{i}" for i in range(1, n + 1)],
        "Age": np.random.randint(18, 26, n).astype(float),
        "Gender": np.random.choice(["Male", "Female", "male", "FEMALE", None], n),
        "Department": np.random.choice(
            ["CSE", "ECE", "MECH", "CIVIL", "cse", "Ece", None], n
        ),
        "CGPA": np.random.uniform(5.0, 10.0, n).round(2),
        "Attendance(%)": np.random.uniform(40, 100, n).round(1),
        "InternshipDone": np.random.choice(["Yes", "No", "yes", "NO", None], n),
        "PlacementStatus": np.random.choice(["Placed", "Not Placed", None], n),
        "Salary(LPA)": np.random.uniform(3, 20, n).round(2),
    }

    df = pd.DataFrame(data)

    # Inject missing values
    for col in ["Age", "CGPA", "Attendance(%)", "Salary(LPA)"]:
        idx = np.random.choice(df.index, size=20, replace=False)
        df.loc[idx, col] = np.nan

    # Inject outliers
    df.loc[np.random.choice(df.index, 5), "CGPA"] = np.random.choice([0.5, 11.0, 12.5], 5)
    df.loc[np.random.choice(df.index, 5), "Salary(LPA)"] = np.random.choice([100, 150, 0.1], 5)

    # Inject duplicates
    duplicates = df.sample(10)
    df = pd.concat([df, duplicates], ignore_index=True)

    return df


# ─────────────────────────────────────────────
# STEP 2: Data Cleaning Functions
# ─────────────────────────────────────────────
def clean_dataset(df):
    report = {}

    # --- Initial Shape ---
    report["initial_shape"] = df.shape
    report["initial_missing"] = df.isnull().sum().to_dict()
    report["initial_duplicates"] = df.duplicated().sum()

    print("\n" + "=" * 55)
    print("  📋 DATA CLEANING REPORT")
    print("=" * 55)
    print(f"  Raw Dataset Shape  : {df.shape}")
    print(f"  Total Duplicates   : {report['initial_duplicates']}")
    print(f"  Missing Values     :\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    # Step A: Remove Duplicates
    df = df.drop_duplicates()
    print(f"\n✅ After Removing Duplicates : {df.shape}")

    # Step B: Standardize Categorical Columns
    df["Gender"] = df["Gender"].str.strip().str.capitalize()
    df["Department"] = df["Department"].str.strip().str.upper()
    df["InternshipDone"] = df["InternshipDone"].str.strip().str.capitalize()

    # Step C: Fill Missing Categorical Values
    df["Gender"].fillna("Unknown", inplace=True)
    df["Department"].fillna("Unknown", inplace=True)
    df["InternshipDone"].fillna("No", inplace=True)
    df["PlacementStatus"].fillna("Not Placed", inplace=True)

    # Step D: Fill Missing Numerical Values with Median
    for col in ["Age", "CGPA", "Attendance(%)", "Salary(LPA)"]:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)

    print("✅ Missing Values Filled (Median for numeric, Mode for categorical)")

    # Step E: Remove Outliers using IQR
    def remove_outliers(df, col):
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        return df[(df[col] >= lower) & (df[col] <= upper)]

    df = remove_outliers(df, "CGPA")
    df = remove_outliers(df, "Salary(LPA)")
    print(f"✅ Outliers Removed  : Shape now → {df.shape}")

    # Step F: Validate CGPA range
    df = df[(df["CGPA"] >= 5.0) & (df["CGPA"] <= 10.0)]

    report["final_shape"] = df.shape
    print(f"\n  ✅ Cleaned Dataset Shape : {df.shape}")
    print("=" * 55)

    return df, report


# ─────────────────────────────────────────────
# STEP 3: Visualization Dashboard
# ─────────────────────────────────────────────
def create_dashboard(df, report):
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor("#F8F9FA")

    # Title Banner
    fig.text(
        0.5, 0.97,
        "📊 Student Data Cleaning & Visualization Dashboard",
        ha="center", va="top", fontsize=18, fontweight="bold", color="#1a1a2e"
    )
    fig.text(
        0.5, 0.945,
        f"Raw: {report['initial_shape']} → Cleaned: {report['final_shape']}  |  "
        f"Duplicates Removed: {report['initial_duplicates']}",
        ha="center", va="top", fontsize=11, color="#555"
    )

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.4,
                           top=0.92, bottom=0.06, left=0.07, right=0.97)

    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948"]

    # ── Plot 1: CGPA Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(df["CGPA"], bins=20, color=colors[0], edgecolor="white", alpha=0.85)
    ax1.set_title("CGPA Distribution", fontweight="bold", fontsize=11)
    ax1.set_xlabel("CGPA")
    ax1.set_ylabel("Count")
    ax1.axvline(df["CGPA"].mean(), color="red", linestyle="--", label=f"Mean: {df['CGPA'].mean():.2f}")
    ax1.legend(fontsize=8)

    # ── Plot 2: Gender Pie Chart
    ax2 = fig.add_subplot(gs[0, 1])
    gender_counts = df["Gender"].value_counts()
    ax2.pie(gender_counts, labels=gender_counts.index, autopct="%1.1f%%",
            colors=colors, startangle=140, textprops={"fontsize": 9})
    ax2.set_title("Gender Distribution", fontweight="bold", fontsize=11)

    # ── Plot 3: Department Bar Chart
    ax3 = fig.add_subplot(gs[0, 2])
    dept_counts = df["Department"].value_counts().head(6)
    bars = ax3.bar(dept_counts.index, dept_counts.values, color=colors, edgecolor="white")
    ax3.set_title("Students by Department", fontweight="bold", fontsize=11)
    ax3.set_xlabel("Department")
    ax3.set_ylabel("Count")
    for bar in bars:
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(int(bar.get_height())), ha="center", va="bottom", fontsize=8)

    # ── Plot 4: CGPA vs Salary Scatter
    ax4 = fig.add_subplot(gs[1, 0:2])
    placed = df[df["PlacementStatus"] == "Placed"]
    not_placed = df[df["PlacementStatus"] == "Not Placed"]
    ax4.scatter(placed["CGPA"], placed["Salary(LPA)"], color=colors[4],
                alpha=0.6, label="Placed", s=40, edgecolors="white")
    ax4.scatter(not_placed["CGPA"], not_placed["Salary(LPA)"], color=colors[2],
                alpha=0.4, label="Not Placed", s=40, edgecolors="white")
    ax4.set_title("CGPA vs Salary (LPA)", fontweight="bold", fontsize=11)
    ax4.set_xlabel("CGPA")
    ax4.set_ylabel("Salary (LPA)")
    ax4.legend(fontsize=9)

    # ── Plot 5: Attendance Box Plot by Department
    ax5 = fig.add_subplot(gs[1, 2])
    top_depts = df["Department"].value_counts().head(4).index
    dept_data = [df[df["Department"] == d]["Attendance(%)"].values for d in top_depts]
    bp = ax5.boxplot(dept_data, labels=top_depts, patch_artist=True)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax5.set_title("Attendance by Department", fontweight="bold", fontsize=11)
    ax5.set_ylabel("Attendance (%)")

    # ── Plot 6: Placement Status Bar
    ax6 = fig.add_subplot(gs[2, 0])
    placement_counts = df["PlacementStatus"].value_counts()
    ax6.bar(placement_counts.index, placement_counts.values,
            color=[colors[4], colors[2]], edgecolor="white", width=0.5)
    ax6.set_title("Placement Status", fontweight="bold", fontsize=11)
    ax6.set_ylabel("Count")
    for i, (val) in enumerate(placement_counts.values):
        ax6.text(i, val + 1, str(val), ha="center", fontsize=9)

    # ── Plot 7: Internship Donut Chart
    ax7 = fig.add_subplot(gs[2, 1])
    intern_counts = df["InternshipDone"].value_counts()
    wedges, texts, autotexts = ax7.pie(
        intern_counts, labels=intern_counts.index, autopct="%1.1f%%",
        colors=[colors[1], colors[3]], startangle=90,
        wedgeprops=dict(width=0.5), textprops={"fontsize": 9}
    )
    ax7.set_title("Internship Done", fontweight="bold", fontsize=11)

    # ── Plot 8: Correlation Heatmap
    ax8 = fig.add_subplot(gs[2, 2])
    num_cols = ["Age", "CGPA", "Attendance(%)", "Salary(LPA)"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax8, linewidths=0.5, annot_kws={"size": 8},
                cbar_kws={"shrink": 0.8})
    ax8.set_title("Correlation Heatmap", fontweight="bold", fontsize=11)

    out_path = f"{OUTPUT_DIR}/dashboard.png"
    plt.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n📊 Dashboard saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────
# STEP 4: Missing Values Heatmap (Before/After)
# ─────────────────────────────────────────────
def plot_missing_heatmap(raw_df, cleaned_df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle("Missing Values: Before vs After Cleaning", fontsize=14,
                 fontweight="bold", y=1.02)

    for ax, df, title in zip(axes, [raw_df, cleaned_df], ["Before Cleaning", "After Cleaning"]):
        sns.heatmap(df.isnull(), cbar=False, cmap="YlOrRd", ax=ax, yticklabels=False)
        ax.set_title(title, fontweight="bold", fontsize=12)
        ax.set_xlabel("Columns")

    plt.tight_layout()
    out_path = f"{OUTPUT_DIR}/missing_values_heatmap.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"📊 Missing values heatmap saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Starting Data Cleaning & Visualization Pipeline...\n")

    # Step 1: Generate raw data
    raw_df = generate_raw_dataset()
    raw_df.to_csv(f"{OUTPUT_DIR}/raw_dataset.csv", index=False)
    print(f"📁 Raw dataset saved → outputs/raw_dataset.csv")

    # Step 2: Clean data
    cleaned_df, report = clean_dataset(raw_df.copy())
    cleaned_df.to_csv(f"{OUTPUT_DIR}/cleaned_dataset.csv", index=False)
    print(f"📁 Cleaned dataset saved → outputs/cleaned_dataset.csv")

    # Step 3: Create dashboard
    create_dashboard(cleaned_df, report)

    # Step 4: Missing values heatmap
    plot_missing_heatmap(raw_df, cleaned_df)

    print("\n✅ All outputs saved in /outputs folder!")
    print("=" * 55)
