# Colab quickstart

1. Upload/extract the project folder into Google Drive or the Colab workspace.
2. Install dependencies:
   ```python
   !pip install -r requirements.txt
   ```
3. Put the dataset into `data/alzheimer_mri/` using the folder layout in the main README.
4. Train:
   ```python
   !python -m src.train --data-dir data/alzheimer_mri --model densenet121 --epochs 5 --batch-size 16
   ```
5. Evaluate:
   ```python
   !python -m src.evaluate --data-dir data/alzheimer_mri --checkpoint artifacts/best_model.pth
   ```
6. Launch Streamlit locally in Colab only after configuring a tunnel if you need a public preview. Do not expose private or identifiable medical images.

For GPU use, select Runtime → Change runtime type → T4 GPU when available.
