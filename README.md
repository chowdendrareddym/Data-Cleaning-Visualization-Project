# 📊 Data Cleaning & Visualization Project

> A complete Python pipeline to clean raw datasets and generate insightful visual dashboards using Pandas, Matplotlib, and Seaborn.

---

## 🗂️ Project Structure

```
data-cleaning-visualization/
│
├── data_cleaning_visualization.py   # Main script
├── outputs/
│   ├── raw_dataset.csv              # Raw (messy) dataset
│   ├── cleaned_dataset.csv          # Cleaned dataset
│   ├── dashboard.png                # Full visualization dashboard
│   └── missing_values_heatmap.png   # Before vs After missing values
└── README.md
```

---

## ✅ Features

| Feature | Description |
|---|---|
| 🗑️ Duplicate Removal | Detects and drops all duplicate rows |
| 🧹 Missing Value Handling | Fills numeric columns with median; categorical with mode |
| 📐 Outlier Detection | Uses IQR method to remove statistical outliers |
| 🔠 Data Standardization | Fixes inconsistent capitalization in categories |
| 📊 Dashboard | 8-panel visualization of key insights |
| 🔥 Heatmap | Before vs After missing value comparison |

---

## 🛠️ Tech Stack

- **Python 3.x**
- **Pandas** – Data manipulation & cleaning
- **NumPy** – Numerical operations
- **Matplotlib** – Plotting & dashboards
- **Seaborn** – Statistical visualizations

---

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/data-cleaning-visualization.git
cd data-cleaning-visualization

# Install dependencies
pip install pandas numpy matplotlib seaborn
```

---

## ▶️ How to Run

```bash
python data_cleaning_visualization.py
```

All outputs will be saved inside the `outputs/` folder automatically.

---

## 📈 Dashboard Preview

The dashboard includes:
1. **CGPA Distribution** – Histogram with mean line
2. **Gender Distribution** – Pie chart
3. **Students by Department** – Bar chart
4. **CGPA vs Salary** – Scatter plot (Placed vs Not Placed)
5. **Attendance by Department** – Box plot
6. **Placement Status** – Bar chart
7. **Internship Done** – Donut chart
8. **Correlation Heatmap** – Numeric feature correlations

---

## 🔄 Data Cleaning Pipeline

```
Raw Dataset (310 rows)
    ↓
Remove Duplicates → 300 rows
    ↓
Standardize Categories (Gender, Department, etc.)
    ↓
Fill Missing Values (Median / Mode)
    ↓
Remove Outliers (IQR Method)
    ↓
Cleaned Dataset (253 rows) ✅
```

---

## 📊 Sample Dataset Columns

| Column | Type | Description |
|---|---|---|
| StudentID | String | Unique student identifier |
| Name | String | Student name |
| Age | Float | Student age |
| Gender | String | Male / Female |
| Department | String | CSE, ECE, MECH, etc. |
| CGPA | Float | Grade point (5.0 – 10.0) |
| Attendance(%) | Float | Class attendance percentage |
| InternshipDone | String | Yes / No |
| PlacementStatus | String | Placed / Not Placed |
| Salary(LPA) | Float | Annual salary in lakhs |

---

## 👤 Author

- **B.Tech Data Science Student**
- Tools: Python, Pandas, Matplotlib, Seaborn

---

## 📄 License

MIT License – Free to use and modify.
