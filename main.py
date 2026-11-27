import pickle
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from grade_tracker import GradeTracker

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent


def save_pickle(value, filename):
    with (PROJECT_DIR / filename).open("wb") as file:
        pickle.dump(value, file)


def load_pickle(filename):
    with (PROJECT_DIR / filename).open("rb") as file:
        return pickle.load(file)


def demonstrate_python_data():
    favorite_fruits = ["apple", "banana", "mango", "strawberry"]
    student_scores = {"Alice": 92, "Bob": 85, "Charlie": 78, "Diana": 95}
    complex_data = {
        "fruits": favorite_fruits,
        "scores": student_scores,
        "metrics": [1.2, 3.4, 5.6, 7.8],
        "active": True,
    }

    save_pickle(favorite_fruits, "fruits.pkl")
    save_pickle(student_scores, "scores.pkl")
    save_pickle(complex_data, "complex_data.pkl")
    print("Data saved successfully!")

    print("Loaded fruits:", load_pickle("fruits.pkl"))
    print("Loaded scores:", load_pickle("scores.pkl"))
    print("Loaded complex data:", load_pickle("complex_data.pkl"))


def demonstrate_grade_tracker():
    ml_course = GradeTracker("Introduction to Machine Learning")
    ml_course.add_grade("Alice", 95)
    ml_course.add_grade("Bob", 87)
    ml_course.add_grade("Charlie", 91)
    ml_course.add_grade("Diana", 84)
    ml_course.add_grade("Eve", 78)

    print(ml_course)
    print(f"Class average: {ml_course.get_average():.1f}")
    top_student, top_grade = ml_course.get_top_student()
    print(f"Top student: {top_student} with grade {top_grade}")
    save_pickle(ml_course, "ml_course_grades.pkl")

    loaded_grades = load_pickle("ml_course_grades.pkl")
    print(loaded_grades)
    print(f"Last updated: {loaded_grades.last_updated}")
    print(f"Current class average: {loaded_grades.get_average():.1f}")

    loaded_grades.add_grade("Frank", 89)
    loaded_grades.add_grade("Grace", 92)
    loaded_grades.add_grade("Hannah", 79)

    print(
        f"Updated class average with {len(loaded_grades.student_grades)} students: "
        f"{loaded_grades.get_average():.1f}"
    )
    top_student, top_grade = loaded_grades.get_top_student()
    print(f"New top student: {top_student} with grade {top_grade}")
    save_pickle(loaded_grades, "ml_course_grades_updated.pkl")


def predict_score(model, hours_studied):
    """Predict a student's score based on hours studied."""
    if hours_studied < 0:
        return "Invalid input: study hours cannot be negative"
    return model.predict(np.array([[hours_studied]]))[0][0]


def demonstrate_linear_regression():
    np.random.seed(42)
    study_hours = np.random.uniform(1, 25, 30).reshape(-1, 1)
    test_scores = 50 + 2 * study_hours + np.random.normal(0, 5, 30).reshape(-1, 1)

    model = LinearRegression()
    model.fit(study_hours, test_scores)

    print("Model trained!")
    print(f"Coefficient: {model.coef_[0][0]:.2f} (score points per study hour)")
    print(f"Intercept: {model.intercept_[0]:.2f} (base score)")

    predictions = model.predict(study_hours)
    print(f"Mean Squared Error: {mean_squared_error(test_scores, predictions):.2f}")
    print(f"R^2 Score: {r2_score(test_scores, predictions):.2f}")

    figure, axes = plt.subplots(figsize=(10, 6))
    axes.scatter(study_hours, test_scores, color="blue", label="Actual scores")
    order = np.argsort(study_hours.ravel())
    axes.plot(
        study_hours[order], predictions[order],
        color="red", linewidth=2, label="Predicted scores",
    )
    axes.set_xlabel("Study Hours per Week")
    axes.set_ylabel("Test Score")
    axes.set_title("Study Hours vs. Test Scores")
    axes.legend()
    axes.grid(True)
    figure.savefig(PROJECT_DIR / "study_hours_model.png")
    plt.close(figure)

    save_pickle(model, "study_hours_model.pkl")
    print("Model saved successfully!")
    loaded_model = load_pickle("study_hours_model.pkl")

    new_study_hours = np.array([5, 10, 15, 20]).reshape(-1, 1)
    predicted_scores = loaded_model.predict(new_study_hours)
    print("Study Hours | Predicted Score")
    print("-" * 30)
    for hours, score in zip(new_study_hours.ravel(), predicted_scores.ravel()):
        print(f"{hours:11.1f} | {score:.1f}")

    print("Prediction function test:")
    for hours in (12.5, 7.8, 22):
        print(
            f"If a student studies for {hours} hours, "
            f"predicted score: {predict_score(loaded_model, hours):.1f}"
        )

    return model, loaded_model


def demonstrate_joblib(model, pickle_model):
    model_path = PROJECT_DIR / "study_hours_model.joblib"
    joblib.dump(model, model_path)
    print("Model saved using joblib!")

    loaded_model = joblib.load(model_path)
    test_hours = np.array([[17.5]])
    pickle_prediction = pickle_model.predict(test_hours)[0][0]
    joblib_prediction = loaded_model.predict(test_hours)[0][0]
    print(f"Prediction using pickle-loaded model: {pickle_prediction:.1f}")
    print(f"Prediction using joblib-loaded model: {joblib_prediction:.1f}")
    print(f"Same prediction: {pickle_prediction == joblib_prediction}")


def main():
    print("Part 1: Pickling regular Python data")
    demonstrate_python_data()

    print("\nPart 2: Pickling a grade tracker")
    demonstrate_grade_tracker()

    print("\nPart 3: Pickling a linear regression model")
    model, pickle_model = demonstrate_linear_regression()

    print("\nPart 4: Saving and loading a model with joblib")
    demonstrate_joblib(model, pickle_model)


if __name__ == "__main__":
    main()
