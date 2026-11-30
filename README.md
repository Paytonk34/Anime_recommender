A Python-based anime recommendation application that helps users discover anime based on their preferred genres.
The application combines genre preferences, user rating data, and machine learning to generate personalized recommendations.

Features
Genre-Based Recommendations: Select one or more genres to receive anime recommendations that match your interests.
Machine Learning: Uses a Random Forest classifier to help predict user interest in anime.
Collaborative Filtering: Incorporates user rating patterns to improve recommendation relevance.
Recommendation Scoring: Combines multiple recommendation methods into a final score.
Interactive Interface: Built with Streamlit to provide a simple, user-friendly experience.
Data Visualization: Displays recommendation information through charts and similarity scores.

Technologies Used
Python
Streamlit
Pandas
Scikit-learn
Random Forest Classifier
Data Processing and Analysis
Machine Learning

How It Works
The application uses anime information and user rating data to generate recommendations.
Loads and processes anime and user rating datasets.
Filters rating data to focus on positive user ratings.
Converts anime genres and popularity information into model features.
Trains a Random Forest classifier to estimate potential user interest.
Combines collaborative filtering, genre matching, and machine learning predictions into a final recommendation score.
Displays recommended anime based on the user's selected genres.

Recommendation Approach
The application uses a hybrid recommendation approach that combines three components:
Collaborative Filtering (40%): Uses patterns from user rating data.
Genre Matching (30%): Considers the user's selected anime genres.
Machine Learning (30%): Uses a Random Forest classifier to estimate recommendation relevance.

Project Purpose
This project was developed to apply Python programming, data analysis, and machine learning concepts to a practical recommendation system.
It provided hands-on experience working with large datasets, developing predictive models, and building an interactive application.
