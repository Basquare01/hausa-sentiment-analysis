import os
import gradio as gr
import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "hausa_sentiment_svm.joblib"
model = joblib.load(MODEL_PATH)

def predict_sentiment(text):
    if not text or not text.strip():
        return "Please enter a Hausa movie review."

    prediction = model.predict([text.strip()])[0]

    descriptions = {
        "Positive": "The review expresses a positive sentiment.",
        "Negative": "The review expresses a negative sentiment.",
        "Neutral": "The review expresses a neutral sentiment."
    }

    return f"Predicted Sentiment: {prediction}\n{descriptions.get(prediction, '')}"

with gr.Blocks(title="Hausa Movie Review Sentiment Analyzer") as demo:
    gr.Markdown(
        "# Hausa Movie Review Sentiment Analyzer\n"
        "### AI-powered sentiment classification for Hausa and English movie reviews.\n"
        "Enter a review below to classify it as Positive, Negative, or Neutral."
    )

    review = gr.Textbox(
        label="Movie Review",
        placeholder="Rubuta sharhin fim a nan...",
        lines=5
    )

    output = gr.Textbox(label="Sentiment Result", lines=2)

    analyze = gr.Button("Analyse Review", variant="primary")
    analyze.click(predict_sentiment, inputs=review, outputs=output)

    gr.Examples(
        examples=[
            ["Wannan fim yana da kyau sosai, na ji dadinsa."],
            ["Fim din bai yi kyau ba, ban ji dadinsa ba."],
            ["Na kalli fim din jiya."],
        ],
        inputs=review
    )

    gr.Markdown(".")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port)
