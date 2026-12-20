import tensorflow as tf
from tensorflow.keras.applications import VGG16, ResNet50, DenseNet121, MobileNetV2
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model

MODEL_CONFIG = {
    "VGG16": (VGG16, vgg_preprocess),
    "ResNet50": (ResNet50, resnet_preprocess),
    "DenseNet121": (DenseNet121, densenet_preprocess),
    "MobileNetV2": (MobileNetV2, mobilenet_preprocess),
}


def preprocess_for_model(images, model_name):
    """Convert normalized grayscale batches to RGB and apply model preprocessing."""
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Unsupported model: {model_name}")

    rgb = tf.repeat(tf.convert_to_tensor(images, dtype=tf.float32), repeats=3, axis=-1)
    # Keras application preprocess_input functions expect pixel values in [0, 255].
    rgb = rgb * 255.0
    preprocess_fn = MODEL_CONFIG[model_name][1]
    return preprocess_fn(rgb)


def build_transfer_model(model_name, image_size=256, learning_rate=1e-4):
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Unsupported model: {model_name}")

    backbone_class = MODEL_CONFIG[model_name][0]
    inputs = Input(shape=(image_size, image_size, 3), name="xray_rgb")
    backbone = backbone_class(
        weights="imagenet",
        include_top=False,
        input_tensor=inputs
    )
    backbone.trainable = False

    x = GlobalAveragePooling2D(name="global_average_pooling")(backbone.output)
    x = Dense(128, activation="relu", name="classifier_dense")(x)
    x = Dropout(0.5, name="classifier_dropout")(x)
    outputs = Dense(1, activation="sigmoid", name="pneumonia_probability")(x)

    model = Model(inputs=inputs, outputs=outputs, name=f"{model_name}_transfer_learning")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model
