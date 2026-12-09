# Model Card

For background on model cards, see [Model Cards for Model Reporting](https://arxiv.org/pdf/1810.03993.pdf).

## Model Details

This model is a binary salary classifier trained by Sabrina McField for the
Udacity FastAPI deployment project. It uses a scikit-learn random forest with
100 trees and a random seed of 42. The model predicts one of two salary classes,
`<=50K` or `>50K`. Categorical features are one-hot encoded, and the model,
categorical encoder, and label binarizer are saved as separate artifacts.

## Intended Use

The model demonstrates how to train, evaluate, and serve a classification model
through a REST API. It is intended for coursework and experimentation with
records that match the Census dataset schema. It is unsuitable for decisions
about an individual's eligibility for employment, credit, benefits, or services.

## Training Data

The provided Census dataset contains 32,561 records, 14 input features, and the
`salary` target. The full dataset contains 24,720 records labeled `<=50K` and
7,841 labeled `>50K`. A stratified 80/20 split with a random seed of 42 assigned
26,048 records to training and preserved the approximate salary class
proportions. The categorical encoder and label binarizer were fitted on the
training set. Question marks in `workclass`, `occupation`, and `native-country`
were retained as categorical values.

## Evaluation Data

The model was evaluated on 6,513 held-out records from the Census dataset using the encoder and label binarizer fitted on the training set. Precision, recall, and F1 were calculated for the full test set and for each distinct value of all eight categorical features present in that set. The record count and scores for each slice are reported in slice_output.txt.

## Metrics

The metrics below treat `>50K` as the positive class.

| Metric | Held-out score | Interpretation |
| --- | ---: | --- |
| Precision | 0.7353 | About 73.5% of records predicted as `>50K` actually had that label. |
| Recall | 0.6378 | The model identified about 63.8% of the records labeled `>50K`. |
| F1 | 0.6831 | The harmonic mean of precision and recall was 0.6831. |

## Ethical Considerations

The training features include race and sex. Predictions may reflect historical
income disparities or patterns associated with these and other features. The
education slice analysis gives a limited view of subgroup performance. It
does not establish equitable performance across race, sex, or combinations
of demographic groups.

## Caveats and Recommendations

Performance varies by education category. For example, the `10th` education
slice contained 204 test records and had precision of 1.0000, recall of 0.1333,
and F1 of 0.2353. The model correctly classified every positive prediction in
that slice while identifying only about 13.3% of its actual `>50K` records.
Review slice sizes and positive-class counts when interpreting subgroup scores.
The evaluation used a holdout from the same dataset. Additional validation on
more recent and representative data would be needed to assess performance in
another population.
