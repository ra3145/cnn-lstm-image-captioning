# Multi-Modal Image Captioning Pipeline (CNN-LSTM)

An end-to-end deep learning architecture that bridges Computer Vision and Natural Language Processing to automatically generate descriptive human-readable captions for images.

## 🧠 Architecture Overview
This project utilizes a **Merge Architecture** built with the Keras Functional API, processing two distinct data modalities simultaneously:

1. **Vision Encoder (Transfer Learning):** - Utilized a pre-trained **VGG16** Convolutional Neural Network.
   - Bypassed the final classification layer to extract a dense `(1, 4096)` feature vector from the `fc2` layer, acting as a rich visual context summarizer.
2. **Language Model (Sequence Processing):**
   - Implemented rigorous text standardization, tokenization, and vocabulary building.
   - Utilized an **Embedding Layer** and an **LSTM (Long Short-Term Memory)** network to process sequential text data and maintain grammatical context.
3. **The Merge & Decoder:**
   - Both data pipelines are compressed via Dense layers and mathematically fused. 
   - The combined state is passed through a final Softmax classification layer to predict the probability distribution of the next word in the sequence.

## ⚙️ Technical Stack
* **Language:** Python
* **Deep Learning Framework:** TensorFlow / Keras (Functional API)
* **Computer Vision:** VGG16, Image Preprocessing
* **Data Manipulation:** NumPy, OS

## 🚀 Pipeline Workflow
1. **Data Engineering:** Automated downloading, slicing, and cleaning of the Flickr8k dataset.
2. **Feature Extraction:** Pre-processed 1,000 images into a dictionary of 4,096-dimensional vectors.
3. **Custom Generator:** Engineered a memory-efficient Keras `Yield` generator to dynamically pad sequences and feed training batches without exhausting RAM.
4. **Inference Loop:** Built an automated feedback loop that initializes with a `<startseq>` token, dynamically predicts the next token based on visual+textual context, and terminates at an `<endseq>` trigger.

## 📈 Next Steps & Optimizations
* Swap VGG16 for ResNet50 or InceptionV3 for deeper feature extraction.
* Implement Attention Mechanisms (Bahdanau/Luong) to allow the model to focus on specific pixel regions while generating specific words.
* Scale training to the full 8,000-image dataset using cloud GPU clusters.