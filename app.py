
import streamlit as st
import pandas as pd
import requests
import tensorflow as tf
import joblib

from transformers import AutoTokenizer
from datetime import datetime


# =========================
# Load model, scaler and tokenizer
# =========================

@st.cache_resource
def load_assets():

    model = tf.saved_model.load("youtube_trending_model")

    predict_fn = model.signatures["serving_default"]

    scaler = joblib.load("scaler.pkl")

    tokenizer = AutoTokenizer.from_pretrained("bert_tokenizer")

    return predict_fn, scaler, tokenizer


model, scaler, tokenizer = load_assets()


# =========================
# YouTube API setup
# =========================

API_KEY = "AIzaSyDsliVUaaUVgM2jLyHPvBoGpJoT6VbMRfU"


# =========================
# Fetch video details
# =========================

def get_video_details(video_id):

    url = "https://www.googleapis.com/youtube/v3/videos"

    params = {
        "part": "snippet,statistics",
        "id": video_id,
        "key": API_KEY
    }

    response = requests.get(url, params=params, timeout=20)
    data = response.json()

    if data.get("error"):
        raise ValueError(data["error"]["message"])

    if data.get("items"):
        return data["items"][0]

    raise ValueError("Could not access the YouTube video.")


# =========================
# Fetch YouTube comments
# =========================

def get_video_comments(video_id, max_comments=50):

    url = "https://www.googleapis.com/youtube/v3/commentThreads"

    comments = []
    next_page = None

    while len(comments) < max_comments:

        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(100, max_comments - len(comments)),
            "textFormat": "plainText",
            "key": API_KEY
        }

        if next_page:
            params["pageToken"] = next_page

        response = requests.get(url, params=params, timeout=20)
        data = response.json()

        if data.get("error"):
            break

        items = data.get("items", [])

        if not items:
            break

        for item in items:

            comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]

            comments.append(comment)

            if len(comments) >= max_comments:
                break

        next_page = data.get("nextPageToken")

        if not next_page:
            break

    return comments


# =========================
# Extract YouTube video ID
# =========================

def extract_video_id(url):

    if "v=" in url:
        return url.split("v=")[-1].split("&")[0]

    elif "youtu.be/" in url:
        return url.split("youtu.be/")[-1].split("?")[0]

    else:
        raise ValueError("Invalid YouTube URL.")


# =========================
# Streamlit UI
# =========================

st.title("YouTube Video Trending Predictor")

url = st.text_input("Enter YouTube Video URL:")

if st.button("Predict"):

    if not url:

        st.warning("Please enter a YouTube URL.")

    else:

        try:

            # =========================
            # Extract video ID
            # =========================

            video_id = extract_video_id(url)


            # =========================
            # Get video details
            # =========================

            item = get_video_details(video_id)

            title = item["snippet"]["title"]

            published_at = item["snippet"]["publishedAt"]

            stats = item.get("statistics", {})

            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            comments_count = int(stats.get("commentCount", 0))


            # =========================
            # Get video comments
            # =========================

            comments = get_video_comments(video_id)

            if comments:

                comments_text = " ".join(comments)

            else:

                comments_text = ""


            # =========================
            # Combine title and comments
            # =========================

            text = title + " " + comments_text


            # =========================
            # BERT tokenization
            # =========================

            encoded = tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=256,
                return_tensors="tf"
            )

            input_ids = encoded["input_ids"]

            attention_mask = encoded["attention_mask"]


            # =========================
            # Numerical features
            # =========================

            published_dt = datetime.strptime(
                published_at,
                "%Y-%m-%dT%H:%M:%SZ"
            )

            num_features = pd.DataFrame([{

                "views": views,
                "likes": likes,
                "comments": comments_count,
                "month": published_dt.month,
                "day": published_dt.day,
                "hour": published_dt.hour,
                "day_of_week": published_dt.weekday()

            }])

            X_num = scaler.transform(num_features)


            # =========================
            # Prediction
            # =========================

            prediction = model(
                input_ids=tf.cast(input_ids, tf.int32),
                attention_mask=tf.cast(attention_mask, tf.int32),
                numeric_features=tf.convert_to_tensor(X_num, dtype=tf.float32)
            )

            prob = float(prediction["dense_7"][0][0].numpy())

            pred = 1 if prob >= 0.5 else 0


            # =========================
            # Display results
            # =========================

            st.subheader("Prediction Results")

            st.write("**Title:**", title)

            st.write(
                f"**Views:** {views:,} | "
                f"**Likes:** {likes:,} | "
                f"**Comments:** {comments_count:,}"
            )

            if pred == 1:

                st.success(
                    f"Predicted to TREND! "
                    f"(Model score: {prob * 100:.1f}%)"
                )

            else:

                st.info(
                    f"Predicted to NOT TREND. "
                    f"(Model score: {(1 - prob) * 100:.1f}%)"
                )


        except Exception as e:

            st.error(f"Failed to predict: {e}")
