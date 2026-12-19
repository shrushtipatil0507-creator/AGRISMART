"""Grad-CAM heatmaps for the MobileNetV2 tomato-leaf model.

Grad-CAM (Selvaraju et al., 2017) shows which regions of the image pushed the
model towards its predicted class:

1. Run the image through the MobileNetV2 base and keep its last convolutional
   feature maps (7 x 7 grid, 1280 channels).
2. Measure how much the class score changes when each channel changes
   (the gradient of the class score with respect to the feature maps).
3. Average those gradients per channel to get one importance weight per
   channel, take the weighted sum of the channels, and keep only the
   positive part. The result is a 7 x 7 map of "where the model looked".
4. Scale the map up to the image size and draw it over the leaf.

The heatmap explains the model's behaviour. It does not prove where the
disease is on the leaf.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.predict_disease import load_disease_model, prepare_image


def _split_model(model):
    """Return (convolutional base, head layers) of the saved classifier."""
    import tensorflow as tf

    for position, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            head = model.layers[position + 1:]
            if not head or not isinstance(head[-1], tf.keras.layers.Dense):
                raise ValueError("Expected the model to end with a Dense layer.")
            return layer, head
    raise ValueError("Could not find the convolutional base inside the disease model.")


def compute_gradcam(image, class_index=None):
    """Return (heatmap, class_index) for an image.

    heatmap is a 2-D array of values from 0 to 1 (7 x 7 for MobileNetV2).
    If class_index is None, the model's predicted class is explained.
    """
    import tensorflow as tf

    model = load_disease_model()
    _, batch = prepare_image(image)
    base, head = _split_model(model)
    dense = head[-1]

    with tf.GradientTape() as tape:
        feature_maps = base(tf.convert_to_tensor(batch), training=False)
        tape.watch(feature_maps)
        x = feature_maps
        for layer in head[:-1]:  # global average pooling and dropout
            x = layer(x, training=False)
        # Use the score before softmax: softmax saturates near 100% and
        # would make the gradients almost zero for confident predictions.
        logits = tf.matmul(x, dense.kernel) + dense.bias
        if class_index is None:
            class_index = int(tf.argmax(logits[0]))
        class_score = logits[:, class_index]

    gradients = tape.gradient(class_score, feature_maps)
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2))
    heatmap = tf.reduce_sum(feature_maps * channel_weights[:, None, None, :], axis=-1)
    heatmap = tf.nn.relu(heatmap)[0].numpy()

    peak = float(heatmap.max())
    if peak > 0:
        heatmap = heatmap / peak
    return heatmap.astype(np.float32), class_index


def overlay_heatmap(image, heatmap, alpha=0.45):
    """Draw the heatmap over the image and return a new RGB image."""
    from matplotlib import colormaps

    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    heatmap = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)

    small = Image.fromarray(np.uint8(heatmap * 255), mode="L")
    resized = np.asarray(small.resize(image.size, Image.BILINEAR), dtype=np.float32) / 255.0
    colored = colormaps["jet"](resized)[:, :, :3]
    colored = Image.fromarray(np.uint8(colored * 255), mode="RGB")
    return Image.blend(image, colored, alpha)
