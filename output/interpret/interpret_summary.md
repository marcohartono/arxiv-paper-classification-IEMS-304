# Problems 3(c), 3(d), 4(e): interpretation and errors

## 3(d) Logistic regression {'l1_ratio': 0, 'C': 1.0}: 10 largest coefficients per category

```
               cs.CL                cs.CV                cs.RO                 cs.CR
1    language (3.95)         image (5.26)         robot (7.36)       security (5.86)
2        llms (3.40)         video (4.42)       robotic (4.23)         attack (4.48)
3      models (2.63)        visual (3.74)        robots (3.85)        attacks (3.76)
4      speech (2.48)        images (3.25)    navigation (3.56)        privacy (3.64)
5         llm (2.28)  segmentation (3.04)  manipulation (3.49)        malware (2.68)
6        text (2.22)        vision (2.51)        action (3.17)  vulnerability (2.40)
7     english (2.05)    multimodal (2.01)      planning (2.82)      malicious (2.27)
8         nlp (1.90)       dataset (1.86)       control (2.62)         threat (2.19)
9   reasoning (1.86)       imaging (1.81)      policies (2.49)        defense (2.14)
10     answer (1.78)   recognition (1.68)    simulation (2.47)          cyber (1.99)
```

Terms with a nonzero coefficient for some category: 5,000 of 5,000

## 3(d) 15 most important terms: random forest (mean impurity decrease) | XGBoost (gain)

- 1. robot            0.0187   | security         0.0271
- 2. image            0.0149   | robot            0.0207
- 3. security         0.0140   | image            0.0122
- 4. attack           0.0132   | robotic          0.0113
- 5. attacks          0.0099   | attack           0.0113
- 6. language         0.0086   | simulation       0.0102
- 7. robotic          0.0084   | cryptographic    0.0095
- 8. robots           0.0079   | images           0.0069
- 9. llms             0.0072   | segmentation     0.0066
- 10. manipulation     0.0072   | privacy          0.0064
- 11. llm              0.0068   | navigation       0.0064
- 12. models           0.0067   | vulnerabilities  0.0058
- 13. visual           0.0063   | video            0.0058
- 14. real             0.0060   | attacks          0.0054
- 15. images           0.0059   | threat           0.0054

## 3(d) Selected tree {'ccp_alpha': 0.001}: 88 leaves, depth 30

- level 0: 'robot' weight <= 0.023?  (6,400 papers)
  - level 1: 'security' weight <= 0.024?  (5,544 papers)
    - level 2: 'image' weight <= 0.045?  (4,882 papers)
    - level 2: 'vision' weight <= 0.097?  (662 papers)
- distinct terms used in any split: 67

## 3(d) Do the models rely on similar words?

- logistic top-10 lists (40 slots, 40 distinct) vs RF top 15: 14 shared: attack, attacks, image, images, language, llm, llms, manipulation, models, robot, robotic, robots, security, visual
- RF top 15 vs XGBoost top 15: 7 shared
- tree's top-3-level split terms (4): image, robot, security, vision; in logistic top 10: 4, in RF top 15: 3

## 3(c) Misclassified test papers: 381 papers wrong for at least one model, 47 wrong for all five

- of the papers all five models get wrong, 36% are also cross-listed in another of the four
- examples (wrong for all five):
  - 2606.02502 true cs.CL, predicted cs.CV; listed in cs.CL: CRAM: Centroid-Routing and Adaptive MoE for Multimodal Continual Instruction Tuning
  - 2606.10803 true cs.CL, predicted cs.RO; listed in cs.CL;cs.AI;cs.CV: Beyond APIs: Probing the Limits of MLLMs in Physical Tool Use
  - 2606.19552 true cs.CL, predicted cs.CV; listed in cs.CL: LaViSA: A Language and Vision Structural Ambiguity Benchmark
  - 2606.20198 true cs.CL, predicted cs.CR; listed in cs.CL: Pitch Spelling Jazz Lead Sheets, Solo Transcriptions, Classical Piano and Monophonic Score
  - 2606.29378 true cs.CL, predicted cs.CV; listed in cs.CL: Cross-Temporal Sinhala OCR: Page-Level Adaptation and Diachronic Analysis
  - 2606.31719 true cs.CL, predicted cs.CV; listed in cs.CL;cs.AI: Seeing Is Not Sharing: Some Vision-Language Models Overestimate Common Ground in Asymmetri

## 4(e) Multinomial logistic regression: 183 misclassified test/external papers; 10 drawn at random (seed 304) for you to read

- saved to output/interpret/errors_for_review_logreg.csv (fill in 'judgment' and 'explanation')
