from flask import Flask, jsonify
import requests
from flask_cors import CORS
import random
from sklearn import svm
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

app = Flask(__name__)
CORS(app)

@app.route("/iris/<n1>/<n2>/<n3>/<n4>")
def quote(n1, n2, n3, n4):
  df = pd.read_csv("Iris.csv")
  
  X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
  
  Y = df[['Species']]
  
  le = LabelEncoder()
  
  yEncoded = le.fit_transform(Y['Species'])
  
  IrisPredictionModel = svm.SVC()
  
  IrisPredictionModel.fit(X, yEncoded)
  
  prediction = IrisPredictionModel.predict([ [float(n1), float(n2), float(n3), float(n4)]] )
  returnToOriginal = le.inverse_transform(prediction)
  return str(returnToOriginal)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
