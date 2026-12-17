"""Spam message detector: a small Gradio web app for the Task 2 model.

Run:  python app.py   then open the local link it prints (http://127.0.0.1:7860).
"""
import gradio as gr

from spam_model import MAX_CHARS, load_model, predict

model = load_model()  # loaded once, when the app starts


def classify(message):
    """Return (result text, class probabilities, note) for the three output boxes."""
    result = predict(model, message)
    if not result["ok"]:
        # Invalid input: explain what to change. Nothing is predicted.
        return "Cannot check this message", None, result["error"]

    spam = result["spam_probability"]
    if result["label"] == "spam":
        verdict = f"SPAM ({spam:.0%} spam probability)"
    else:
        verdict = f"NOT SPAM ({spam:.0%} spam probability)"

    if not result["known_words"]:
        note = (
            "None of these words were in the training messages, so this answer is only "
            "the model's default guess. Do not rely on it."
        )
    elif result["unknown_words"]:
        shown = ", ".join(result["unknown_words"][:8])
        note = f"Words the model has never seen (ignored): {shown}."
    else:
        note = "All words in this message were seen during training."
    return verdict, {"spam": spam, "not spam (ham)": 1 - spam}, note


with gr.Blocks(title="Spam message detector") as demo:
    gr.Markdown(
        "# Spam message detector\n"
        "Type or paste a text message and the model says whether it looks like spam.\n\n"
        "**A learning project. It can be wrong:** do not use it to block or delete real "
        "messages without checking them yourself."
    )
    with gr.Row():
        with gr.Column():
            message = gr.Textbox(
                lines=5,
                label="Message",
                placeholder="Paste a text message here",
                info=f"English text, up to {MAX_CHARS:,} characters.",
            )
            with gr.Row():
                clear = gr.Button("Clear")
                check = gr.Button("Check message", variant="primary")
        with gr.Column():
            verdict = gr.Textbox(label="Result", interactive=False)
            probabilities = gr.Label(label="Probability", num_top_classes=2)
            note = gr.Textbox(label="Note", interactive=False, lines=2)

    gr.Examples(
        label="Examples (click one, then Check message)",
        examples=[
            ["Are we still meeting at the library at 5?"],
            ["Congratulations! You have won a free laptop. Claim your prize now at http://prize-claim.example"],
            ["Your OTP for login is 482913. Do not share it with anyone."],
            ["12345 !!! ???"],
        ],
        inputs=message,
    )

    outputs = [verdict, probabilities, note]
    check.click(classify, inputs=message, outputs=outputs)
    message.submit(classify, inputs=message, outputs=outputs)
    clear.click(lambda: ("", "", None, ""), outputs=[message, *outputs])

if __name__ == "__main__":
    demo.launch()
