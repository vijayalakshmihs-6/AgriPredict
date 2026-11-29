# Training the models

Three notebooks, one per model. Run them on Kaggle, download the outputs, and copy them into `backend/MLmodels/models/`.

| Notebook | Dataset to add on Kaggle (`+ Add Input`) | GPU | Produces |
|---|---|---|---|
| `01_crop_recommendation.ipynb` | **Crop Recommendation Dataset** (Atharva Ingle) | no | `rf_crop_model.pkl`, `crop_scaler.pkl`, `crop_label_encoder.pkl` |
| `02_yield_prediction.ipynb` | **Crop Yield in Indian States Dataset** (Akshat Gupta) | no | `yield_model.pkl`, `yield_encoders.pkl` |
| `03_disease_detection.ipynb` | **PlantVillage Dataset** (Abdallah Ali) | **yes** | `disease_model.onnx`, `disease_classes.json` |

## Steps (per notebook)

1. kaggle.com -> **Create -> New Notebook** -> **File -> Import Notebook** and upload the `.ipynb`.
2. Right panel: **+ Add Input** and add the dataset from the table. For notebook 3 also set **Settings -> Accelerator -> GPU** and **Internet -> On**.
3. **Run All.** Read the printed accuracy numbers. Notebooks 1 and 2 take about a minute, notebook 3 roughly 10-25 minutes.
4. Open the **Output** tab, download the files (or the `*_models.zip`) and put them in `backend/MLmodels/models/`.

## Verify before deploying

```bash
pip install -r backend/requirements.txt
python training/verify_models.py backend/MLmodels/models [optional_leaf_photo.jpg]
```

It loads the files through the same code the API uses and prints a prediction for each feature. Give it a real leaf photo to check the disease model properly.

## Good to know

- **scikit-learn must be 1.5.2** (pinned in `backend/requirements.txt`). Notebooks 1 and 2 install it in their first cell. If a notebook says the version is wrong, use *Run -> Restart session* and run all cells again.
- **`disease_model.onnx` and `disease_classes.json` must come from the same run.** The notebook writes both; do not mix files from different runs.
- The disease model is trained on PlantVillage, which are clean, single-leaf studio photos. Accuracy on the validation split will look very high (95%+), but on photos taken in a field it will be lower. Test with real photos, and consider adding field images later.
- Yield predictions come from state-level government data (1997-2020). Treat them as a guide for the region, not a forecast for one field.
- The trained model files are small (a few MB for the `.pkl` files, about 9 MB for the ONNX), so commit them directly. Git LFS is not needed.
- Trained on a different machine from where it is served? Nothing else to match: the ONNX file is self-contained and the pickles only need the pinned scikit-learn.
