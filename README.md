# Cats vs Dogs — SVM classifier

This workspace contains a notebook `svm.ipynb` that trains a Support Vector Machine (SVM) to classify images of cats and dogs.

Getting started
1. Create a virtual environment (recommended) and activate it.
2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Open and run `svm.ipynb` with Jupyter / VS Code. The notebook expects the following structure in the workspace:

```
PetImages/
  Cat/
  Dog/
```

Notes
- The notebook resizes images to 64x64 and uses PCA to reduce dimensionality before training an SVM. Training may take several minutes depending on hardware.
- The trained model is saved to `models/svm_cat_dog.joblib`.

If you want a faster iteration during development, you can modify the notebook to limit images loaded (pass `max_images` to the loader) or reduce `PCA_COMPONENTS`.
