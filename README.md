# Turkish News Classification: BiLSTM, 1D-CNN and BERTurk

Deep learning term project. It classifies Turkish news articles into seven categories (world, economy, culture, health, politics, sports, technology) and asks one question: with a small labelled data set, is it better to train a model from scratch or to fine-tune a pre-trained one?

## Results (test set)

| Model | Macro-F1 | Parameters |
|---|---|---|
| TF-IDF + logistic regression (baseline) | 0.902 | 0.9 M |
| BiLSTM, from scratch | 0.809 ± 0.028 | 4.1 M |
| 1D-CNN, from scratch | 0.817 ± 0.008 | 4.0 M |
| **BERTurk, fine-tuned** | **0.914 ± 0.002** | 110.6 M |

Deep models: mean ± standard deviation over seeds 42, 7 and 123. With only 10% of the training articles, BERTurk still reaches 0.87.

## Data

[TTC4900](https://www.kaggle.com/datasets/savasy/ttc4900): 4,900 articles, 4,539 after removing exact duplicates. Split 70/15/15, stratified. The notebook downloads the data automatically; this repository does not contain a copy.

## How to run

1. Open `turkce_haber_siniflandirma.ipynb` in Google Colab.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Select **Runtime > Run all**. A full run takes a little over one hour.

To run it on your own computer, install the packages with `pip install -r requirements.txt`. A GPU is needed for BERTurk in practice. For a quick test of the code, set `HIZLI_MOD = True` in the settings cell.

Seeds are fixed, but GPU training can give slightly different numbers.

## Experiments

| Section | Content |
|---|---|
| Deney 0 | Classical baseline |
| Deney 1, 1b | Overfitting: dropout, L2, early stopping (20 and 40 epochs) |
| Deney 2 | BiLSTM: layers, units, learning rate, embedding size |
| Deney 3 | 1D-CNN: layers, filters, regularization |
| Deney 4 | BERTurk: learning rate, frozen vs. fine-tuned |
| Final | Comparison on the test set, confusion matrix |
| Deney 5 | Effect of the amount of training data |
| Deney 6 | Final comparison with three seeds |

`results/` contains tables and figures from the runs. The notebook text and figure labels are in Turkish. The 40-epoch and three-seed runs (Deney 1b and 6) were done separately and their output files are not in this folder.

## Use of AI

The student ran the deep-learning experiments on Google Colab, decided to include the additional experiments (40 epochs, three seeds, classical baseline), studied the code and the results, and presented the project in class. Claude (Anthropic) was used as an AI assistant for the code, the slides and the report. All reported numbers come from real runs of the notebook.

## References

- S. Yıldırım and T. Yıldız, "A comparative analysis of text classification for Turkish language," 2018, doi: 10.5505/pajes.2018.15931
- S. Schweter, "BERTurk - BERT models for Turkish," 2020, doi: 10.5281/zenodo.3770924
