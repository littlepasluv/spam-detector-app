# Spam Message Detector — Web App and Model Card

A small web app for the spam model from Task 2. Type a text message, press **Check message**, and the app says whether it looks like spam and how sure the model is. Built with [Gradio](https://www.gradio.app/) and scikit-learn.

**Model chosen from Tasks 1-4:** the Task 2 spam detector (TF-IDF + Logistic Regression), saved with `joblib` as `model.joblib`.

## Screenshots

**1. Working input** — a prize message is flagged as spam with a 95% spam probability.

![The app classifying a prize message as spam](screenshots/working.png)

**2. Invalid input** — the message box is empty. The app does not crash and does not guess; it says what to do.

![The app showing a helpful message for an empty input](screenshots/invalid.png)

## How to run

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open the link it prints, usually <http://127.0.0.1:7860>.

`model.joblib` is included, so the app starts straight away. To train it again from the data:

```bash
python train_and_save.py
```

If `model.joblib` was saved with a different scikit-learn version and will not load, `app.py` trains it again from `sms_messages.csv` by itself (about one second).

**In Google Colab:** upload the files, run `!pip install -r requirements.txt`, then change the last line of `app.py` to `demo.launch(share=True)` and run `!python app.py`. Colab prints a temporary public link.

**Live app:** not published. To publish it free on Hugging Face Spaces, create a new Space with the **Gradio** SDK and upload `app.py`, `spam_model.py`, `model.joblib`, `sms_messages.csv` and `requirements.txt`.

## What is included

| File | What it does |
|---|---|
| `app.py` | The Gradio web app. |
| `spam_model.py` | Shared code: text cleaning, training, input checks and prediction. |
| `train_and_save.py` | Trains the model, prints the test metrics, saves `model.joblib` and `metrics.json`. |
| `model.joblib` | The saved model (TF-IDF vectorizer and classifier in one pipeline). |
| `metrics.json` | The test-set metrics printed by `train_and_save.py`. |
| `sms_messages.csv` | The training data. |
| `requirements.txt` | The packages to install. |
| `screenshots/` | The two screenshots above. |

## Input checks

The app checks the message before it predicts anything:

| Input | What the app shows |
|---|---|
| Empty, or only spaces | "Please type a message first. The box is empty." |
| More than 1,000 characters | "That message is too long: 1,500 characters. Please shorten it to 1,000 characters or fewer." |
| No letters, e.g. `12345 !!! ???` | "I could not find any words in that message. Please type a sentence with letters, not only numbers or symbols." |
| Words the model has never seen | It still answers, and adds a note that the answer is only the model's default guess. |

---

# Model card: SMS spam detector

## Model details

- **Type:** TF-IDF features (`TfidfVectorizer`, default settings) + Logistic Regression (`max_iter=1000`, `random_state=42`), in one scikit-learn pipeline.
- **Input:** one text message, up to 1,000 characters. It is lowercased, punctuation is removed and repeated spaces are collapsed.
- **Output:** `spam` or `ham` (not spam), with the spam probability. The label is `spam` when the probability is above 50%.
- **Version and date:** 1.0, December 2026. Trained with scikit-learn 1.10.0.
- **Author:** Prio Kus Nugroho ([littlepasluv](https://github.com/littlepasluv)), VirtualWorks AI & Machine Learning internship, Task 5.

## Purpose (intended use)

A learning demo that shows how a text classifier works: paste a message and see whether a bag-of-words model thinks it looks like spam. It is for students and reviewers who want to try the Task 2 model without opening a notebook.

## Where it should NOT be used

- **Not for blocking, deleting or hiding real messages automatically.** A person must make the final decision.
- **Not as a security tool.** It does not detect phishing, fraud or malware, and "not spam" does not mean a message is safe. An OTP or bank message it marks as "not spam" can still be part of a scam.
- **Not for messages in other languages**, and not for email, chat apps or social media posts. It was trained on short English practice SMS only.
- **Not for decisions about people**, such as reporting, banning or judging a sender.

## Data

- **Source:** `sms_messages.csv`, the practice SMS dataset supplied by **VirtualWorks** in the Task 2 project files. The messages were written for practice: phone numbers start with `01234` and links end in `.example`, so none of them is real.
- **Size:** 5,520 messages, 4,730 ham and 790 spam (14% spam).
- **Cleaning:** 2,947 messages are repeated copies. They are removed before splitting, leaving 2,573 unique messages (1,862 ham, 711 spam), so the same message is never in both the training and the test set.
- **Split:** 80% training (2,058) and 20% test (515: 373 ham, 142 spam), stratified by label, `random_state=42`. The vectorizer is fitted on the training messages only.

## Metrics

Measured on the 515 test messages, which were not used for training. These are the same numbers as the Task 2 notebook.

| Metric (test set) | Value |
|---|---:|
| Precision (spam) | 100.00% |
| Recall (spam) | 93.66% |
| F1 (spam) | 96.73% |
| Accuracy | 98.25% |

| | Predicted ham | Predicted spam |
|---|---:|---:|
| **Actual ham** | 373 | 0 |
| **Actual spam** | 9 | 133 |

Accuracy alone is misleading here: a model that always answers "ham" scores 72.43% accuracy on this test set while catching no spam at all. Precision and recall for the spam class show what matters.

## Known limitations

1. **It only knows 1,592 words.** Any word outside the training vocabulary is ignored. If none of the words are known, every message gets the same default answer: "not spam" with a 27% spam probability. This happens for other languages (`Selamat! Anda menang hadiah gratis...`) and for disguised spelling (`c0ngr4ts y0u w0n a fr33 pr1ze`). The app shows a note when this happens.
2. **It misses spam written like a normal conversation.** All 9 test mistakes are spam predicted as ham. For example, `Sorry wrong number. By the way, do you invest in stocks? Hurry!` gets a 27% spam probability, because the model only counts words and these words are ordinary.
3. **The data is small and written for practice.** 2,058 training messages from one source cannot represent real SMS traffic, so the 100% precision is a result on this test set, not a promise for real messages. Real spam changes over time and this model does not learn after training.
4. **Some training labels look wrong.** 36 texts appear in the dataset with both labels, and a few messages labelled spam read like ordinary messages. The model learns from these mistakes too.
5. **It ignores word order, links and numbers as such.** `not free` and `free` both count the word "free". A link is seen as one unknown word, so the model cannot tell a safe link from a dangerous one.

## Ethical considerations

- **A real message marked as spam** could make someone miss something important, such as a bank alert or a message from family. On the test set this did not happen (0 of 373), but the test set is small.
- **A spam message marked as not spam** could make someone trust a scam. The model misses about 6 in 100 spam messages on the test set, and more when the spam is in another language or uses new wording.
- **How the risk is reduced:** the app states that it is a learning project, shows the probability instead of only a label, tells the user when it has not recognised the words, and never blocks or deletes anything. The app does not store or send the messages typed into it, and the training data contains no real phone numbers or personal messages.

## Checklist

- A fresh install with `pip install -r requirements.txt` works (tested in a new virtual environment with Python 3.13).
- Empty or invalid input shows a helpful message instead of crashing.
- The model card names more than two limitations.
