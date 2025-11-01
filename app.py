from flask import Flask, request, render_template
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Train model
texts = ["I love coding", "This is terrible", "Amazing experience", "I hate bugs"]
labels = [1, 0, 1, 0]

cv = CountVectorizer()
X = cv.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']
    data = cv.transform([text])
    pred = model.predict(data)[0]
    result = "Positive 😊" if pred == 1 else "Negative 😞"
    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
