from pathlib import Path
import cv2
import numpy as np

LABELS = ("NORMAL", "PNEUMONIA")


def load_split(data_dir: str, image_size: int = 256):
    """Load one dataset split as grayscale float32 images and integer labels."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    images, targets = [], []
    skipped = 0

    for class_index, class_name in enumerate(LABELS):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                skipped += 1
                continue
            try:
                image = cv2.resize(
                    image, (image_size, image_size),
                    interpolation=cv2.INTER_AREA
                )
            except cv2.error:
                skipped += 1
                continue

            images.append(image)
            targets.append(class_index)

    if not images:
        raise ValueError(f"No readable images found in {data_dir}")

    x = np.asarray(images, dtype=np.float32)[..., np.newaxis] / 255.0
    y = np.asarray(targets, dtype=np.int32)

    print(
        f"Loaded {len(y)} images from {data_dir} "
        f"(NORMAL={(y == 0).sum()}, PNEUMONIA={(y == 1).sum()}, skipped={skipped})"
    )
    return x, y


def load_dataset(train_dir, val_dir, test_dir, image_size=256):
    x_train, y_train = load_split(train_dir, image_size)
    x_val, y_val = load_split(val_dir, image_size)
    x_test, y_test = load_split(test_dir, image_size)
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
