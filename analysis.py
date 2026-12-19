"""Student performance analysis. Prepare the data without training a model."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

project = Path(__file__).resolve().parent
output = project / "outputs"
output.mkdir(exist_ok=True)

# %% Part 1 - Student records
students = pd.read_csv(project / "students.csv")
print("Complete dataset")
print(students.to_string(index=False))
print("\nFirst five records")
print(students.head().to_string(index=False))

# %% Part 1 - Basic checks
marks = students["Final_Marks"]
print(f"\nAverage final mark: {marks.mean():.2f}")
print("Highest final mark:", marks.max())
print("Lowest final mark:", marks.min())
print("Shape:", students.shape)
print("Column names:", ", ".join(students.columns[:4]))
print("             ", ", ".join(students.columns[4:]))
print("\nData types and missing values")
summary = pd.DataFrame({
    "Data type": students.dtypes,
    "Missing values": students.isna().sum()
})
print(summary.to_string())

# %% Part 2 - Shared chart settings
names = students["Student_Name"]
attendance = students["Attendance"]
hours = students["Study_Hours"]
plt.rcParams.update({"font.size": 11, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False})


def save_chart(filename):
    """Save the current graph and close it before drawing the next one."""
    plt.tight_layout()
    plt.savefig(output / filename, dpi=180)
    plt.close()


# %% Graph 1 - Line chart
plt.figure(figsize=(10, 4.8))
plt.plot(names, marks, color="green", marker="o", linestyle="--",
         linewidth=2, label="Final marks")
plt.title("Final marks by student")
plt.xlabel("Student")
plt.ylabel("Final marks out of 100")
plt.xticks(rotation=55, ha="right")
plt.ylim(35, 105)
plt.grid(axis="y", alpha=0.3)
plt.legend(loc="upper right")
save_chart("01_line.png")

# %% Graph 2 - Vertical bar chart
plt.figure(figsize=(10, 4.8))
bars = plt.bar(names, marks, color="skyblue", width=0.6)
plt.bar_label(bars, padding=3)
plt.title("Comparison of final marks")
plt.xlabel("Student")
plt.ylabel("Final marks out of 100")
plt.xticks(rotation=55, ha="right")
plt.ylim(0, 106)
plt.grid(axis="y", alpha=0.3)
save_chart("02_bars.png")

# %% Graph 3 - Horizontal bar chart
plt.figure(figsize=(10, 7))
plt.barh(names, attendance, color="orange", height=0.72)
for row, value in enumerate(attendance):
    plt.text(1, row, f"{value}%", va="center", fontsize=10)
plt.axvline(75, color="#34495e", linestyle="--", label="75% reference")
plt.title("Attendance by student")
plt.xlabel("Attendance (%)")
plt.ylabel("Student")
plt.xlim(0, 106)
plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.35)
plt.legend(loc="lower right", bbox_to_anchor=(1, 1), fontsize=9)
save_chart("03_attendance.png")

# %% Graph 4 - Scatter plot
plt.figure(figsize=(10, 4.8))
plt.scatter(hours, marks, color="red", marker="o", s=100)
plt.title("Daily study hours and final marks")
plt.xlabel("Daily study hours")
plt.ylabel("Final marks out of 100")
plt.ylim(40, 100)
plt.grid(alpha=0.3)
save_chart("04_scatter.png")

# %% Graph 5 - Histogram
plt.figure(figsize=(10, 4.8))
counts, edges, bars = plt.hist(marks, bins=5, color="purple",
                               edgecolor="black")
plt.bar_label(bars, fmt="%d", padding=4)
plt.title("Distribution of final marks")
plt.xlabel("Final marks out of 100")
plt.ylabel("Number of students")
plt.xticks(edges)
plt.ylim(0, max(counts) + 1)
plt.grid(axis="y", alpha=0.3)
save_chart("05_histogram.png")

# %% Part 3 - Check what the graphs show
print("\nHighest:", names[marks == marks.max()].tolist(), marks.max())
print("Lowest:", names[marks == marks.min()].tolist(), marks.min())
print("Attendance below 75%")
print(students.loc[attendance < 75, ["Student_Name", "Attendance"]]
      .to_string(index=False))
print(f"Study hours and marks correlation: {hours.corr(marks):.3f}")
print("A relationship alone does not prove cause and effect.")
print("Students in each histogram interval")
for i, count in enumerate(counts):
    end = "]" if i == len(counts) - 1 else ")"
    print(f"[{edges[i]:g}, {edges[i+1]:g}{end} : {int(count)}")
print("Students scoring at least 80:", int((marks >= 80).sum()))

# %% Part 4 - Separate the inputs and the target
students["Pass"] = (marks >= 60).astype(int)
features = ["Attendance", "Study_Hours", "Assignment_Marks", "Quiz_Marks"]
X = students[features]
y = students["Pass"]
print("\nX - four input features")
print(X.to_string())
print("\ny - Pass (1 = pass, 0 = fail)")
print(y.to_string())
print("Passed:", int(y.sum()), " Failed:", int((y == 0).sum()))
students.to_csv(output / "students_with_pass.csv", index=False)

# %% Part 5 - Split the inputs and labels together
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
print("\nX_train:", len(X_train), " y_train:", len(y_train))
print("X_test: ", len(X_test), " y_test: ", len(y_test))

# Check the order of the original row numbers as well as the pass labels.
for group, inputs, labels in [("Train", X_train, y_train),
                              ("Test", X_test, y_test)]:
    same_order = inputs.index.equals(labels.index)
    correct_labels = labels.equals((marks.loc[inputs.index] >= 60).astype(int))
    print(group, "rows match:", same_order, " Labels correct:", correct_labels)
    assert same_order and correct_labels
    print(group, "IDs:", " ".join(students.loc[inputs.index, "Student_ID"]))

assert X_train.index.intersection(X_test.index).empty
assert len(X_train) + len(X_test) == len(students)
print("No overlap. All students are included.")
print("Five graphs and the labeled CSV are in the outputs folder.")
