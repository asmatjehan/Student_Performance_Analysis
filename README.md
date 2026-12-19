# University Student Performance Analysis and ML Data Preparation System

This project uses 20 fictional student records to compare attendance, study time
and final marks. It prepares data for a future pass/fail prediction task.
It does not train a model.

## Tools

- Python 3 (tested with 3.12)
- Pandas for reading and checking the records
- Matplotlib for five graphs
- Scikit-learn for the train/test split
- Git for version history

## Run the project

Open a terminal in the folder containing `analysis.py` and `students.csv`.
On Windows, run these commands in PowerShell.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analysis.py
```

On macOS or Linux, run these commands in a terminal.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis.py
```

## Features and files

1. Read `students.csv` into a Pandas DataFrame. Print all rows, the first
   five rows, average, maximum, minimum, shape, column names, types and
   missing-value counts.
2. Save a line chart, two bar charts, a scatter plot and a five-bin
   histogram in `outputs/`. The script saves images without opening windows.
3. List students with attendance below 75% and check the patterns in the graphs.
4. Add `Pass` to `outputs/students_with_pass.csv`. A final mark of at least
   60 gives 1 and a lower mark gives 0. Print X and y separately.
5. Split X and y together using `test_size=0.25` and `random_state=42`.
   Check the row order, labels, overlap and total number of records.

Attendance is a percentage, study time is in hours per day and all marks are
out of 100. The four inputs are attendance, study time, assignment marks
and quiz marks. Final marks determine the target, so they are excluded from X.

## How to check the example run

| Check | Expected result for the supplied CSV |
| --- | --- |
| Original table | 20 rows, 7 columns, no missing values |
| Final marks | Average 71.50, highest 95 (Sana), lowest 45 (Hamza) |
| Attendance below 75% | Bilal, Faiz, Noor, Hamza and Zain |
| Most common interval | 75 to 84 inclusive, with 6 students |
| Labels | 15 passes and 5 failures |
| Training and test sets | 15 and 5 rows, respectively, with matching labels |

The cutoff matters. Ali scored 60 and passed. Bilal scored 59 and failed.
Ali's attendance was exactly 75%, so he is outside the below-75% group.

The scatter plot slopes upward, but students who studied for two hours
scored 59, 60 and 73. Study time alone cannot explain every result.
The sample shows an association and cannot establish cause and effect.
