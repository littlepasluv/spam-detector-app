"""Train the Task 2 spam model on sms_messages.csv and save it as model.joblib.

Run:  python train_and_save.py
"""
import json

import joblib

from spam_model import HERE, MODEL_PATH, train

model, metrics = train()
joblib.dump(model, MODEL_PATH)
(HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

print(f"Messages: {metrics['messages']} ({metrics['unique_messages']} after removing repeated copies)")
print(f"Train: {metrics['train']} | Test: {metrics['test']}")
print("Test set, spam class:")
print(f"  precision {metrics['precision_spam']:.2%}")
print(f"  recall    {metrics['recall_spam']:.2%}")
print(f"  F1        {metrics['f1_spam']:.2%}")
print(f"  accuracy  {metrics['accuracy']:.2%}")
print("Confusion matrix (rows: actual ham, spam):", metrics["confusion_matrix"])
print("Saved model.joblib and metrics.json")
