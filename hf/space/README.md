---
title: DR Grade
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: mit
models:
  - erdionatola/dr-grade-efficientnet-b0
short_description: Diabetic retinopathy grade + Grad-CAM. Not for clinical use.
---

# DR Grade demo

> **Not for clinical use.** Portfolio project. It is not a medical device and must not be used to diagnose, screen or treat anyone.

Choose a colour fundus photo to get:
- a diabetic retinopathy grade (0-4);
- the model's P(grade > k) for k = 0-3 and its expected grade;
- a Grad-CAM overlay.

The model is v2: EfficientNet-B0 with a CORN ordinal head, trained on APTOS 2019 (non-commercial use only). It runs **in your browser** with onnxruntime-web, so the photo is never uploaded.
- Held-out test QWK: 0.892 (v1: 0.872).
- On photos from another clinic and camera (IDRiD), it calls about 3 in 10 healthy eyes mild. Mild is below the referral line, but a "Mild" result on a healthy photo from another camera is not a finding.

- Code (MIT): https://github.com/tolaerdiona-commits/dr-grade
- Model card and weights (CC BY-NC 4.0): https://huggingface.co/erdionatola/dr-grade-efficientnet-b0

## Example images

None of the examples come from APTOS or any training data. They were taken with other cameras, so the model can under-grade them (domain shift); it calls the proliferative example mild. Credits:

- *Fundus photograph of normal left eye*: Mikael Häggström, CC0 1.0 ([source](https://commons.wikimedia.org/wiki/File:Fundus_photograph_of_normal_left_eye.jpg))
- *Fundus - diabetic retinopathy*: Hao S. et al. (2022), "Clinical evaluation of AI-assisted screening for diabetic retinopathy in rural areas of midwest China", PLoS One 17(10): e0275983, CC BY 4.0 ([source](https://commons.wikimedia.org/wiki/File:Fundus_-_diabetic_retinopathy.png))
- *Fundus Proliferative retinopathy EDA01*: National Eye Institute, National Institutes of Health, public domain ([source](https://commons.wikimedia.org/wiki/File:Fundus_Proliferative_retinopathy_EDA01.JPG))
