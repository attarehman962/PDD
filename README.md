# Plant Disease Detection

A deep learning project that identifies plant diseases from a photo of a leaf. Upload an image and the model
predicts one of **36 classes** (24 diseases and 12 healthy leaf types across 14 crops), showing its top 3
guesses with confidence.

**Team:** Atta Ur Rehman · Wasay · Faseeh
**Course:** AI Lab, Fall 2026

## How It Works

The model uses **transfer learning** with **VGG19**, a convolutional neural network pre-trained on ImageNet:

```
Leaf image (256×256×3)
   → VGG19 base, frozen (20.0M params)   extracts edges, colours, textures
   → Flatten (32,768 values)
   → Dense 256, ReLU (8.4M params)       learns disease patterns
   → Dense 36, Softmax                   one probability per class
```

- **Dataset:** [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), 52,814 training images of single leaves
- **Training:** Adam optimizer, categorical cross-entropy, batch size 32, data augmentation (rotation, shifts, flips),
  early stopping and model checkpointing on validation accuracy
- **Framework:** TensorFlow 2.15 / Keras

## Quick Start

You only need [Docker](https://docs.docker.com/get-docker/) (with Docker Compose) and `make`. Python and TensorFlow
are installed inside the container.

```bash
make up
```

Then open **http://localhost:5000**, choose a leaf image (try one from the `test/` folder) and click
**Detect Disease**. The first build downloads TensorFlow and takes a few minutes; the model then takes a few
seconds to load.

Stop it with:

```bash
make down
```

## Commands

Run `make` on its own to list these.

| Command | What it does |
|---|---|
| `make up` | Start the web app in the background at http://localhost:5000 |
| `make run` | Start the web app in the foreground (Ctrl+C to stop) |
| `make down` | Stop all containers |
| `make logs` | Follow the web app's logs |
| `make predict IMAGES=test` | Classify every image in a folder (or a single file) from the terminal |
| `make train EPOCHS=50 STEPS=16` | Retrain the model; **overwrites `best_model.h5`** |
| `make notebook` | Start Jupyter Lab; open the `http://127.0.0.1:8888/lab?token=…` link it prints |
| `make shell` | Open a shell inside the container |
| `make build` | Build the Docker image |
| `make clean` | Remove containers, the image and caches |

Example output of `make predict`:

```
0dc0626e-…___FAM_B.Msls 4017.JPG    Grape — Esca (Black Measles)                100.0%
0a08af15-…___RS_L.Scorch 0054.JPG   Strawberry — Leaf scorch                     91.4%
```

## Project Structure

```
├── Plant_disease_detection.ipynb   Original notebook: data validation, training, Tkinter GUI (commented)
├── best_model.h5                   Trained model (180 MB)
├── Train/                          Training images, one folder per class
├── Valid/                          Validation images, one folder per class
├── test/                           Sample images for trying the app
├── src/
│   ├── predictor.py                Loads the model, preprocesses images, predicts (shared by app and CLI)
│   ├── app.py                      Flask web app
│   ├── templates/index.html        Web page
│   ├── predict.py                  Command-line prediction
│   ├── train.py                    Training script (same setup as the notebook)
│   └── classes.json                The 36 class names, in model output order
├── Dockerfile                      Python 3.11 + TensorFlow 2.15 image
├── docker-compose.yml              Services: web, notebook, cli
├── requirements.txt                Python dependencies
└── Makefile                        Shortcuts for the commands above
```

The project folder is mounted into the container, so code changes and a newly trained model are picked up
without rebuilding the image. Files the container creates are owned by your user, not root.

## Training

```bash
make train                       # same settings as the notebook: 16 batches per epoch
make train STEPS=1651            # use every image each epoch (52,814 / 32), much slower on a CPU
make train EPOCHS=20 STEPS=200   # any combination
```

Training data must be organised as one folder per class, with the same class folders in `Train/` and `Valid/`:

```
Train/
├── Tomato___Late_blight/
│   ├── image001.jpg
│   └── …
└── Tomato___healthy/
    └── …
```

To add a new disease, add a new folder of images to both and retrain. The output layer size and
`src/classes.json` are updated automatically. VGG19's ImageNet weights (~80 MB) are downloaded the first time.

## Results

Evaluated on a balanced random sample of 720 images (20 per class):

| Metric | Result |
|---|---|
| Top-1 accuracy (first guess correct) | 52% |
| Top-3 accuracy (correct answer in the three shown) | 72% |
| Correct crop identified | 72% |

The model reaches 95% on classes such as Corn Common Rust, Grape Esca and Tomato Yellow Leaf Curl Virus, but is
weak on classes with few training images: the 9 smallest classes average 11% accuracy and the 9 largest 77%.

## Known Limitations

- **Short training:** the model was trained with 16 batches (512 images) per epoch, about 1% of the data. Training
  on full epochs (`make train STEPS=1651`) should improve accuracy.
- **Class imbalance:** classes range from 35 images (Apple Cedar Rust) to 5,507 (Orange Citrus Greening).
  Class weights or oversampling would help the small classes.
- **No independent test set:** the notebook builds `Valid/` by copying images from `Train/`, so the accuracy above
  is not measured on a fully held-out set.
- **Lab photos only:** PlantVillage images show single leaves on plain backgrounds; real field photos will be harder.
- **No "unknown" class:** any image, even a non-leaf, is assigned one of the 36 classes.
- **Notebook GUI bug:** the Tkinter GUI in the notebook scales pixels by 1/255 instead of using VGG19's
  `preprocess_input`, so its predictions are unreliable. The web app and `make predict` use the correct
  preprocessing. The Tkinter GUI also cannot open from inside Docker; use the web app instead.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot connect to the Docker daemon` | Start Docker, e.g. `sudo systemctl start docker` |
| `permission denied` on the Docker socket | Add yourself to the docker group: `sudo usermod -aG docker $USER`, then log out and in |
| Port 5000 already in use | `make up PORT=5050`, then open http://localhost:5050 |
| Page does not load right after `make up` | The model is still loading; wait a few seconds or check `make logs` |
| Jupyter asks for a password or token | Use the full link with `?token=…` printed by `make notebook` |

## Acknowledgements

- Dataset: PlantVillage, Hughes & Salathé, *An open access repository of images on plant health to enable the
  development of mobile disease diagnostics* (2015)
- Model: VGG19, Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (2014)
# PDD
