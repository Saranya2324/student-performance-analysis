# ==========================================
# STUDENT PERFORMANCE ANALYSIS PROJECT
# Exploratory Data Analysis using Python
# ==========================================

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# VISUAL STYLE SETTINGS
# ==========================================
sns.set_style("whitegrid")
sns.set_palette("Set2")
plt.rcParams["figure.figsize"] = (8,5)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12

# ==========================================
# DATA LOADING
# ==========================================
# Load dataset from data folder
df = pd.read_csv("data/students.csv")

# ==========================================
# BASIC DATA EXPLORATION
# ==========================================
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nBasic Statistics:")
print(df.describe())

# ==========================================
# AVERAGE SCORE ANALYSIS
# ==========================================
print("\nAverage Score:")
print("Math Average:", df["math score"].mean())
print("Reading Average:", df["reading score"].mean())
print("Writing Average:", df["writing score"].mean())

# Gender-wise comparison
print("\nAverage Math Score by Gender:")
print(df.groupby("gender")["math score"].mean())

# ==========================================
# DATA VISUALIZATION
# ==========================================

# Distribution of math scores
plt.figure()
sns.histplot(df["math score"], kde=True, bins=20)
plt.title("Distribution of Math Scores")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("images/math_distribution.png")
plt.show()

# Gender vs Math Score
plt.figure()
sns.barplot(x="gender", y="math score", data=df, ci=None)
plt.title("Average Math Score by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Math Score")
plt.tight_layout()
plt.savefig("images/gender_math_comparison.png")
plt.show()

# Parental education impact
plt.figure()
sns.barplot(
    x="parental level of education",
    y="math score",
    data=df,
    ci=None
)
plt.xticks(rotation=40)
plt.title("Impact of Parental Education on Math Scores")
plt.xlabel("Parental Education Level")
plt.ylabel("Average Math Score")
plt.tight_layout()
plt.savefig("images/parental_education_impact.png")
plt.show()

# ==========================================
# FEATURE ENGINEERING
# ==========================================

# Create total and average score columns
df["total_score"] = df["math score"] + df["reading score"] + df["writing score"]
df["average_score"] = df["total_score"] / 3

print("\nTop 5 students by Total score:")
print(df.sort_values("total_score", ascending=False).head())

# ==========================================
# PERFORMANCE CLASSIFICATION
# ==========================================

# Function to categorize students based on total score
def categorize(score):
    if score >= 250:
        return "Excellent"
    elif score >= 180:
        return "Good"
    else:
        return "Need Improvement"

# Apply classification
df["performance_category"] = df["total_score"].apply(categorize)

print("\nPerformance Category Count:")
print(df["performance_category"].value_counts())

# ==========================================
# CORRELATION ANALYSIS
# ==========================================

plt.figure()
correlation = df[["math score", "reading score", "writing score"]].corr()
sns.heatmap(correlation, annot=True, fmt=".2f", linewidths=1)
plt.title("Correlation Between Subject Scores")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png")
plt.show()

# ==========================================
# FINAL INSIGHTS
# ==========================================
print("\nProject Insights:")
print("1. Reading scores have the highest average among the three subjects.")
print("2. Male students perform better in mathematics on average.")
print("3. Students with highly educated parents tend to score higher in math.")
print("4. The dataset contains no missing values, indicating clean data.")
print("5. There is a strong positive correlation between reading and writing scores.")
print("6. High-performing students constitute a significant portion of the dataset.")
print("7. Academic performance is influenced by parental education levels.")
print("8. Score distribution appears approximately normal across subjects.")