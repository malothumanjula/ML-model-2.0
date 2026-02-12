import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# ----------------------------
# 1. Load Dataset
# ----------------------------
df = pd.read_csv("telugu_movies_2025.csv")

# ----------------------------
# 2. Basic Cleaning
# ----------------------------
df = df.dropna(subset=["critic_rating", "genre"])

# ----------------------------
# 3. Create Target Column
# Recommended = rating >= 3.0
# ----------------------------
df["recommended"] = df["critic_rating"].apply(lambda x: 1 if x >= 3.0 else 0)

# ----------------------------
# 4. Encode Genre
# ----------------------------
le = LabelEncoder()
df["genre_encoded"] = le.fit_transform(df["genre"])

# ----------------------------
# 5. Define Features & Target
# ----------------------------
X = df[["critic_rating", "genre_encoded"]]
y = df["recommended"]

# ----------------------------
# 6. Split Data
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 7. Train Model
# ----------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# ----------------------------
# 8. Check Accuracy
# ----------------------------
accuracy = model.score(X_test, y_test)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# ----------------------------
# 9. Recommend Top Movies
# ----------------------------
print("\nTop Recommended Movies:")
top_movies = df[df["recommended"] == 1].sort_values(
    by="critic_rating", ascending=False
)

print(top_movies[["movie_title", "critic_rating"]])

# ----------------------------
# 10. User Prediction
# ----------------------------
print("\nAvailable Genres:")
for g in le.classes_:
    print("-", g)

rating_input = float(input("\nEnter critic rating: "))
genre_input = input("Enter genre exactly as shown above: ")

try:
    genre_encoded = le.transform([genre_input])[0]
    prediction = model.predict([[rating_input, genre_encoded]])

    if prediction[0] == 1:
        print("\n✅ This movie would be Recommended!")
    else:
        print("\n❌ This movie would NOT be Recommended!")
except:
    print("\n⚠ Invalid genre entered.")