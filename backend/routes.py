from flask import Blueprint
from flask import jsonify
from flask import request

from backend.predictor import predict_loan

routes = Blueprint("routes", __name__)

@routes.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        result = predict_loan(data)

        return jsonify(result)

    except Exception as e:

        return jsonify(
            {
                "error": str(e)
            }
        ), 400