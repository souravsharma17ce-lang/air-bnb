from pathlib import Path

from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from src.Airbnb.pipelines.Prediction_Pipeline import CustomData, PredictPipeline

app = Flask(__name__)


def get_available_cities():
    all_cities = set()
    csv_dirs = [Path("Artifacts"), Path("Notebook_Experiments/Data")]

    for csv_dir in csv_dirs:
        if not csv_dir.exists():
            continue
        for csv_path in sorted(csv_dir.rglob("*.csv")):
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue

            if "city" in df.columns:
                all_cities.update(
                    str(city).strip()
                    for city in df["city"].dropna().astype(str)
                    if str(city).strip()
                )

    if all_cities:
        return sorted(all_cities)

    return ["NYC", "SF", "DC", "LA", "Chicago", "Boston"]

# Define the home route
@app.route("/", methods=["GET", "POST"])
def home():
    cities = get_available_cities()
    selected_city = request.form.get("city") if request.method == "POST" else ""
    if selected_city not in cities:
        selected_city = cities[0] if cities else ""

    if request.method == "POST":
        try:
            # Validate and convert form data to CustomData object
            data = CustomData(
                property_type=request.form.get("property_type"),
                room_type=request.form.get("room_type"),
                amenities=(request.form.get("amenities")),
                accommodates=(request.form.get("accommodates")),
                bathrooms=(request.form.get("bathrooms")),
                bed_type=request.form.get("bed_type"),
                cancellation_policy=request.form.get("cancellation_policy"),
                cleaning_fee=(request.form.get("cleaning_fee")),
                city=request.form.get("city"),
                host_has_profile_pic=request.form.get("host_has_profile_pic"),
                host_identity_verified=request.form.get("host_identity_verified"),
                host_response_rate=request.form.get("host_response_rate"),
                instant_bookable=request.form.get("instant_bookable"),
                latitude=(request.form.get("latitude")),
                longitude=(request.form.get("longitude")),
                # number_of_reviews removed from UI; left as None (placeholder handled in pipeline)
                number_of_reviews=None,
                review_scores_rating=(request.form.get("review_scores_rating")),
                bedrooms=(request.form.get("bedrooms")),
                beds=(request.form.get("beds"))
            )

            final_data = data.get_data_as_dataframe()

            # Make prediction (model predicts `log_price`)
            predict_pipeline = PredictPipeline()
            pred = predict_pipeline.predict(final_data)
            log_price = float(pred[0])
            # Convert log price to USD (assume natural log was used during training)
            try:
                price_usd = float(np.exp(log_price))
            except Exception:
                price_usd = float(np.exp(log_price))

            # Determine target currency
            currency = request.form.get('currency', 'INR')

            # Convert USD to INR (approximate rate)
            USD_TO_INR = 82.0
            price_inr = price_usd * USD_TO_INR

            # Use model predicted base price, but keep it within a reasonable wider range
            try:
                bedrooms = int(float(request.form.get('bedrooms', 1)))
            except Exception:
                bedrooms = 1
            room_type = request.form.get('room_type', 'Entire Home/Apt')

            if room_type == 'Shared Room':
                max_base = 7000
            elif room_type == 'Private Room':
                max_base = 12000
            else:
                max_base = 15000

            base_price_inr = min(max(price_inr, 1500), max_base)

            # Build adjustment factors based on review, room type, bedrooms, and single bed
            try:
                review_rating_5 = float(request.form.get('review_scores_rating', 0.0))
            except Exception:
                review_rating_5 = 0.0
            review_rating_5 = min(max(review_rating_5, 0.0), 5.0)

            try:
                beds = int(float(request.form.get('beds', 1)))
            except Exception:
                beds = 1

            # Review factor: 0-5 rating maps to a mild adjustment below base
            review_factor = 0.86 + (review_rating_5 / 5.0) * 0.10

            # Room type factor: entire home stays closer to base, private is moderate, shared gets the larger discount
            if room_type == 'Private Room':
                room_factor = 0.94
            elif room_type == 'Shared Room':
                room_factor = 0.90
            else:
                room_factor = 0.97

            # Bedrooms factor: small rooms get a small extra discount, larger rooms stay closer to base
            if bedrooms <= 1:
                bedroom_factor = 0.92
            elif bedrooms == 2:
                bedroom_factor = 0.95
            else:
                bedroom_factor = 0.98

            # Single-bed discount when only one bed is available
            single_factor = 0.91 if beds <= 1 else 1.00

            adjust_factor = review_factor * room_factor * bedroom_factor * single_factor
            adjust_factor = min(adjust_factor, 0.99)
            adjusted_price_inr = base_price_inr * adjust_factor
            adjusted_price_inr = max(adjusted_price_inr, base_price_inr * 0.85, 1500)
            adjusted_price_inr = min(adjusted_price_inr, base_price_inr)

            # Formatting helpers
            def format_inr(x):
                return f"₹{x:,.0f}"

            def format_usd(x):
                return f"${x:,.2f}"

            # Prepare display values based on currency selection
            if currency == 'USD':
                base_display = format_usd(base_price_inr / USD_TO_INR)
                adjusted_display = format_usd(adjusted_price_inr / USD_TO_INR)
            else:
                base_display = format_inr(base_price_inr)
                adjusted_display = format_inr(adjusted_price_inr)

            return render_template(
                "index.html",
                base_display=base_display,
                adjusted_display=adjusted_display,
                currency=currency,
                cities=cities,
                selected_city=selected_city,
            )

        except Exception as e:
            # Handle exceptions gracefully
            error_message = f"Error during prediction: {str(e)}"
            return render_template("error.html", error_message=error_message)

    else:
        # Render the initial page
        return render_template("index.html", cities=cities, selected_city=selected_city)

# Execution begins
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=8080, debug=True)
