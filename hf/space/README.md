---
title: DR Grade
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: GRADIO_VERSION
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
models:
  - erdionatola/dr-grade-efficientnet-b0
short_description: Diabetic retinopathy grade + Grad-CAM. Not for clinical use.
---

# DR Grade demo

> **Not for clinical use.** Portfolio project. It is not a medical device and must not be used to diagnose, screen or treat anyone.

Upload a colour fundus photo to get a diabetic retinopathy grade (0-4), the model's continuous score and a Grad-CAM overlay. EfficientNet-B0 trained on APTOS 2019 (non-commercial use only). Held-out test QWK 0.872.

- Code (MIT): https://github.com/tolaerdiona-commits/dr-grade
- Model card and weights (CC BY-NC 4.0): https://huggingface.co/erdionatola/dr-grade-efficientnet-b0

## Example images

None of the examples come from APTOS or any training data. They were taken with other cameras, so the model tends to under-grade them (domain shift):

- *Fundus photograph of normal left eye*: Mikael Häggström, CC0 1.0 ([source](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg))
- *Fundus - diabetic retinopathy*: Hao S. et al. (2022), "Clinical evaluation of AI-assisted screening for diabetic retinopathy in rural areas of midwest China", PLoS One 17(10): e0275983, CC BY 4.0 ([source](https://commons.wikimedia.org/wiki/File:Fundus_-_diabetic_retinopathy.png))
- *Fundus Proliferative retinopathy EDA01*: National Eye Institute, National Institutes of Health, public domain ([source](https://commons.wikimedia.org/wiki/File:Fundus_Proliferative_retinopathy_EDA01.JPG))
