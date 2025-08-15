Spam Detector Project

This is my simple spam detector project. It uses machine learning to check whether a message is spam or not spam (ham).

Project Files

spam_detector.py → main Python file with the code

spam_ham_dataset.csv → dataset with spam and ham messages

spam_svm_model.pkl → saved trained model

venv/ → virtual environment (not needed on GitHub)

How to Run?

Clone the repo:

git clone <your-repo-url>


Go inside the folder:

cd spam_detector_proj


Install the requirements:

pip install -r requirements.txt


Run it:

python spam_detector.py

What I Used?

Python

Pandas, NumPy

Scikit-learn

What It Does?

Trains a spam detection model

Saves the model for later use

Predicts if a new message is spam or not
