# 📚 Book Recommendation Engine using KNN

A collaborative filtering book recommendation system built with K-Nearest Neighbors, completed as part of the [freeCodeCamp Machine Learning with Python Certification](https://www.freecodecamp.org/learn/machine-learning-with-python/).

---

## Overview

This project implements a book recommendation algorithm that suggests similar books based on user rating patterns. Given a book title, the model returns the 5 most similar books along with their distances, using the **K-Nearest Neighbors** algorithm from scikit-learn.

---

## Dataset

The project uses the **[Book-Crossings dataset](http://www2.informatik.uni-freiburg.de/~cziegler/BX/)**, which contains:

- 1.1 million ratings (on a scale of 1–10)
- 270,000 books
- 90,000 users

---

## How It Works

1. **Data Loading** – Downloads and extracts `BX-Books.csv` and `BX-Book-Ratings.csv` from the freeCodeCamp CDN.
2. **Data Cleaning** – Filters out users with fewer than 200 ratings and books with fewer than 100 ratings to reduce sparsity and improve recommendation quality.
3. **Pivot Table** – Constructs a user–book rating matrix (books as rows, users as columns).
4. **Model Training** – Fits a `NearestNeighbors` model using cosine similarity on the sparse matrix.
5. **Recommendation Function** – `get_recommends(book_title)` returns the input book and a list of 5 similar books with their distances.

---

## Usage

Open the notebook in Google Colab or Jupyter:

```bash
fcc_book_recommendation_knn.ipynb
```

Call the recommendation function:

```python
get_recommends("The Queen of the Damned (Vampire Chronicles (Paperback))")
```

Example output:

```
[
  'The Queen of the Damned (Vampire Chronicles (Paperback))',
  [
    ['Catch 22', 0.793983519077301],
    ['The Witching Hour (Lives of the Mayfair Witches)', 0.7448656558990479],
    ['Interview with the Vampire', 0.7345068454742432],
    ['The Tale of the Body Thief (Vampire Chronicles (Paperback))', 0.5376338362693787],
    ['The Vampire Lestat (Vampire Chronicles, Book II)', 0.5178412795066833]
  ]
]
```

---

## Requirements

- Python 3.x
- pandas
- numpy
- scikit-learn
- scipy

Install dependencies:

```bash
pip install pandas numpy scikit-learn scipy
```

---

## Project Structure

```
fcc_book_recommendation_knn/
├── fcc_book_recommendation_knn.ipynb   # Main notebook
└── LICENSE                             # MIT License
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

- [freeCodeCamp](https://www.freecodecamp.org/) for the project challenge and starter code
- [Cai-Nicolas Ziegler](http://www2.informatik.uni-freiburg.de/~cziegler/BX/) for the Book-Crossings dataset
