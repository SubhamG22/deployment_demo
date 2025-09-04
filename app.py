from flask import Flask, render_template, request
from model import load_model

app = Flask(__name__)
model = load_model()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    if request.method == "POST":
        try:
            height_cm = float(request.form["height"])   
            if height_cm <= 0:
                error = "Height must be a positive number"
            elif height_cm > 300:
                error = "Please provide a realistic number"
            else: 
                height_m = height_cm / 100   
                pred = model.predict([[height_m]])[0]
                prediction = round(pred, 2)
        except ValueError:
            error = "Please Enter valid number for height"
        except Exception as e:
            error = f"An error occurred: {str(e)}"
    return render_template("index.html", prediction=prediction, error = error)

if __name__ == "__main__":
    app.run(debug=False)
