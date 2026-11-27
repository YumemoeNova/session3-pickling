# Pickling in Python

Session 3 practice on saving and loading Python data and trained models. The regression uses the course example's 30 synthetic observations with random seed 42.

## Run the examples

The submitted files were generated with Python 3.12.10. From the repository root, install the pinned dependencies and run the script.

```sh
python -m pip install -r requirements.txt
python main.py
```

The script writes the following files to the repository root.

| Part | Output |
| --- | --- |
| 1. Python data | `fruits.pkl`, `scores.pkl`, `complex_data.pkl` |
| 2. Grade tracker | `ml_course_grades.pkl`, `ml_course_grades_updated.pkl` |
| 3. Linear regression | `study_hours_model.pkl`, `study_hours_model.png` |
| 4. Joblib | `study_hours_model.joblib` |

Run from the repository root when importing the stored grade trackers so Python can locate the `GradeTracker` class in `grade_tracker.py`. Only load pickle and joblib files from sources you trust.
