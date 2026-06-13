                       SMS Spam Classifier

A machine learning web app that classifies SMS messages as spam or ham(not spam).

--Mid-Term AI Project | Marium Ahmad--

How to Run Locally
1. Clone the repository:
   git clone https://github.com/YOUR_USERNAME/sms-spam-classifier.git
   cd sms-spam-classifier
2. Install dependencies:
   pip install -r requirements.txt
3. Run the app:
   streamlit run app.py
Tech Stack
- Python, Streamlit, scikit-learn, NLTK
Dataset
UCI SMS Spam Collection (5,572 messages)
Model
Voting Classifier (Naive Bayes + Logistic Regression) with TF-IDF Bigrams
