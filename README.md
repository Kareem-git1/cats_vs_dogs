# Cats vs Dogs Image Classification

Deep Learning final project by **Kareem**.

- **Live app:**(https://catsvsdogs-xc8daqgajbkzyinrymchn6.streamlit.app/)
- **Video explanation:** _add your video link here_
- **Main Epsilon AI repository:**(https://catsvsdogs-xc8daqgajbkzyinrymchn6.streamlit.app/)

## Proposal
**Problem.** Automatically classify a pet photo as a cat or a dog, for example to tag photos on animal-shelter
and adoption websites.

**Dataset.** [Kaggle Cats and Dogs (Microsoft)](https://www.microsoft.com/en-us/download/details.aspx?id=54765),
about 25,000 labelled real-world photos. The notebook downloads it, removes corrupted and duplicate files, and uses
a balanced sample of 5,000 images per class (70% train, 15% validation, 15% test).

**Why Deep Learning.** The input is raw pixels with large variation in pose, breed, lighting and background.
CNNs learn the needed visual features from data.

## Models
ANN, basic CNN, improved CNN (BatchNorm, Dropout, augmentation) and MobileNetV2 transfer learning with
fine-tuning, plus controlled experiments on layers, filters, activations, dropout, optimizer, batch size, epochs
and learning rate. Results are saved to `artifacts/experiments.csv`; final test scores to
`artifacts/test_metrics.json`.

## Files
| File | Purpose |
|---|---|
| `cats_vs_dogs.ipynb` | all the work: preparation, exploration, training, evaluation |
| `app.py` | Streamlit web app |
| `artifacts/` | saved model, preprocessing settings, results (created by the notebook) |
| `requirements.txt` | packages for the app (rewritten by the notebook with the exact versions) |
| `requirements-training.txt` | exact training versions (created by the notebook) |

## Reproduce
1. Open the notebook in Google Colab, select a T4 GPU and run all cells.
2. Unzip the downloaded `deployment_files.zip` next to `app.py`.
3. `pip install -r requirements.txt` then `streamlit run app.py`.

Random seeds are fixed (42). GPU training can still differ slightly between runs.
