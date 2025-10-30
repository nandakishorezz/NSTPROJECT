import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image
import numpy as np
import io
import base64

# Load pre-trained NST model from TensorFlow Hub (Arbitrary Image Stylization)
hub_model = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')

def load_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert('RGB')
    img = img.resize((256, 256))
    img = np.array(img) / 255.0
    img = img[np.newaxis, ...]
    return tf.constant(img, dtype=tf.float32)

def stylize_image(content_bytes, style_bytes):
    content = load_image(content_bytes)
    style = load_image(style_bytes)

    stylized = hub_model(tf.constant(content), tf.constant(style))[0]
    stylized = tf.squeeze(stylized, axis=0)

    img = Image.fromarray((stylized.numpy() * 255).astype(np.uint8))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded_image}"
