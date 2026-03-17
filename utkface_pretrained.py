import os
import math
import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical, Sequence
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, CSVLogger
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf


DATASET_PATH = "UTKFace"          
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
INITIAL_EPOCHS = 12
FINE_TUNE_EPOCHS = 12
CHECKPOINT_PATH = "mobilenet_age_gender_best.keras"
FINAL_MODEL_PATH = "mobilenet_age_gender_model.keras"
MONITOR_METRIC = "val_gender_output_accuracy"  

np.random.seed(SEED)
tf.random.set_seed(SEED)


def load_data(dataset_path=DATASET_PATH, img_size=IMG_SIZE):
    images, ages, genders = [], [], []
    files = sorted(os.listdir(dataset_path))
    for filename in files:
        try:
            parts = filename.split("_")
            if len(parts) < 2:
                continue
            age = int(parts[0])
            gender = int(parts[1])
            if gender not in (0, 1):
                continue
            path = os.path.join(dataset_path, filename)
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = preprocess_input(img.astype("float32"))
            images.append(img)
            ages.append(age)
            genders.append(gender)
        except Exception:

            continue

    X = np.array(images, dtype="float32")
    y_age = np.array(ages, dtype="float32").reshape(-1, 1)   
    y_gender = np.array(genders, dtype="int32")             
    return X, y_age, y_gender


class MultiOutputDataSequence(Sequence):

    def __init__(self, X, y_gender_onehot, y_age, datagen=None, batch_size=32, shuffle=True, seed=None):
        self.X = X
        self.y_gender = y_gender_onehot.astype("float32")
        self.y_age = y_age.astype("float32")
        self.datagen = datagen
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed if seed is not None else np.random.randint(1e6)
        self.indices = np.arange(len(self.X))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.X) / float(self.batch_size))

    def __getitem__(self, idx):
        start = idx * self.batch_size
        end = min((idx + 1) * self.batch_size, len(self.X))
        batch_idx = self.indices[start:end]

        batch_x = np.empty((len(batch_idx),) + self.X.shape[1:], dtype="float32")
        batch_y_gender = np.empty((len(batch_idx),) + self.y_gender.shape[1:], dtype="float32")
        batch_y_age = np.empty((len(batch_idx),) + self.y_age.shape[1:], dtype="float32")

        for i, j in enumerate(batch_idx):
            img = self.X[j]
            if self.datagen is not None:
                transformed = self.datagen.random_transform(img)
                transformed = self.datagen.standardize(transformed)
            else:
                transformed = img
            batch_x[i] = transformed
            batch_y_gender[i] = self.y_gender[j]
            batch_y_age[i] = self.y_age[j]

        return batch_x, (batch_y_gender, batch_y_age)

    def on_epoch_end(self):
        if self.shuffle:
            rng = np.random.RandomState(self.seed)
            rng.shuffle(self.indices)


def build_model(img_size=IMG_SIZE):
    base = MobileNetV2(input_shape=(img_size[0], img_size[1], 3), include_top=False, weights="imagenet")
    for layer in base.layers:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)

    g = Dense(128, activation="relu")(x)
    gender_out = Dense(2, activation="softmax", name="gender_output")(g)

    a = Dense(128, activation="relu")(x)
    age_out = Dense(1, activation="linear", name="age_output")(a)

    model = Model(inputs=base.input, outputs=[gender_out, age_out])
    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss={"gender_output": "categorical_crossentropy", "age_output": "mae"},
        metrics={"gender_output": "accuracy", "age_output": "mae"}
    )
    return model, base


def main():
    print("[INFO] Loading dataset...")
    X, y_age, y_gender = load_data()
    print(f"[INFO] Loaded: X={X.shape}, y_age={y_age.shape}, y_gender={y_gender.shape}")
    assert X.shape[0] == y_age.shape[0] == y_gender.shape[0], "Dataset length mismatch!"

    # One-hot encode gender
    y_gender_onehot = to_categorical(y_gender, num_classes=2).astype("float32")

    # Train/test split
    X_train, X_test, y_age_train, y_age_test, y_gender_train, y_gender_test = train_test_split(
        X, y_age, y_gender_onehot, test_size=0.20, random_state=SEED, shuffle=True
    )

    print("[INFO] Train/test shapes:")
    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"  y_gender_train: {y_gender_train.shape}, y_age_train: {y_age_train.shape}")

    datagen = ImageDataGenerator(
        rotation_range=12,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.08,
        horizontal_flip=True
    )

    model, base_model = build_model()
    model.summary()

    checkpoint = ModelCheckpoint(CHECKPOINT_PATH, monitor=MONITOR_METRIC,
                                 verbose=1, save_best_only=True, mode="max")
    reduce_lr = ReduceLROnPlateau(monitor=MONITOR_METRIC, factor=0.5, patience=3, verbose=1, mode="max")
    csv_logger = CSVLogger("training_log.csv", append=True)

    train_seq = MultiOutputDataSequence(X_train, y_gender_train, y_age_train, datagen,
                                        batch_size=BATCH_SIZE, shuffle=True, seed=SEED)
    val_seq = MultiOutputDataSequence(X_test, y_gender_test, y_age_test, None,
                                      batch_size=BATCH_SIZE, shuffle=False, seed=SEED)

    print("[INFO] Starting initial training (base frozen)...")
    try:
        history = model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=INITIAL_EPOCHS,
            callbacks=[checkpoint, reduce_lr, csv_logger]
        )
    except KeyboardInterrupt:
        print("[INFO] Training interrupted by user. Saving current model state...")
        model.save(FINAL_MODEL_PATH)
        raise

    N = 40
    print(f"[INFO] Unfreezing top {N} layers for fine-tuning...")
    for layer in base_model.layers[-N:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss={"gender_output": "categorical_crossentropy", "age_output": "mae"},
        metrics={"gender_output": "accuracy", "age_output": "mae"}
    )

    print("[INFO] Starting fine-tuning...")
    try:
        fine_history = model.fit(
            train_seq,
            validation_data=val_seq,
            epochs=FINE_TUNE_EPOCHS,
            callbacks=[checkpoint, reduce_lr, csv_logger]
        )
    except KeyboardInterrupt:
        print("[INFO] Training interrupted by user during fine-tune. Saving current model state...")
        model.save(FINAL_MODEL_PATH)
        raise

    print(f"[INFO] Saving final model to {FINAL_MODEL_PATH} ...")
    model.save(FINAL_MODEL_PATH)
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
