# News-Topic-Classification
NLP project for news topic classification using AG News dataset and multiple machine learning models.
Data Preparation

The AG News dataset was used for the news topic classification task.

Dataset Information
* 4 categories: World, Sports, Business, and Sci/Tech.
* Original training data: 120,000 articles.
* Original test data: 7,600 articles.

Data Preprocessing

* Checked missing values and empty text fields.
* Checked duplicate articles.
* Combined news titles and descriptions into one text column.
* Cleaned text and handled HTML entities.
* Converted class labels into numerical labels.
* Removed duplicate articles and checked overlap between training and test data.

Dataset Splitting

The training data was divided into:

* Training set
* Validation set

The original test set was kept separate for final evaluation.

Processed Data Files

The processed datasets are saved in data/processed/:

* train.csv
* val.csv
* test.csv
* split_info.json

The raw datasets are stored separately in data/raw/.
