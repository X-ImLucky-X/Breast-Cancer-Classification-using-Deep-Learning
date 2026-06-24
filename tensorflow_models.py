import os
import tensorflow as tf
from tensorflow.keras import layers

# Custom Keras Layers for Vision Transformer (ViT)
class Patches(layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches

    def get_config(self):
        config = super().get_config()
        config.update({"patch_size": self.patch_size})
        return config

class PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )

    def call(self, patch):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patch) + self.position_embedding(positions)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_patches": self.num_patches,
            "projection_dim": self.projection.units
        })
        return config

def create_vit_classifier(image_size=224, patch_size=16, projection_dim=64, num_heads=4, transformer_layers=2):
    """Creates a custom Keras Vision Transformer (ViT) model."""
    num_patches = (image_size // patch_size) ** 2
    inputs = layers.Input(shape=(image_size, image_size, 3))
    
    # Patch creation and embedding
    patches = Patches(patch_size)(inputs)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(patches)

    # Transformer block stack
    for _ in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1, x1)
        x2 = layers.Add()([attention_output, encoded_patches])
        
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = layers.Dense(projection_dim * 2, activation=tf.nn.gelu)(x3)
        x3 = layers.Dense(projection_dim, activation=tf.nn.gelu)(x3)
        encoded_patches = layers.Add()([x3, x2])

    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    representation = layers.GlobalAveragePooling1D()(representation)
    representation = layers.Dropout(0.3)(representation)
    
    logits = layers.Dense(1)(representation)
    return tf.keras.Model(inputs=inputs, outputs=logits)

def create_swin_classifier(image_size=224, patch_size=4, projection_dim=96, num_heads=3):
    """Creates a simplified hierarchical Swin-like Vision Transformer."""
    num_patches = (image_size // patch_size) ** 2
    inputs = layers.Input(shape=(image_size, image_size, 3))
    
    # Stage 1: Patch extraction & projection
    patches = Patches(patch_size)(inputs)
    x = PatchEncoder(num_patches, projection_dim)(patches)
    
    # Stage 2: Local Window attention representation
    x1 = layers.LayerNormalization(epsilon=1e-6)(x)
    attention_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=projection_dim, dropout=0.1
    )(x1, x1)
    x2 = layers.Add()([attention_output, x])
    
    # Stage 3: Hierarchical Merging (Pooling to reduce sequence length)
    representation = layers.LayerNormalization(epsilon=1e-6)(x2)
    representation = layers.GlobalAveragePooling1D()(representation)
    
    features = layers.Dense(projection_dim, activation=tf.nn.gelu)(representation)
    logits = layers.Dense(1)(features)
    
    return tf.keras.Model(inputs=inputs, outputs=logits)


class TensorFlowBreastCancerPipeline:
    def __init__(self, data_path, batch_size=32, magnification=None, split=0.95):
        self.data_path = data_path
        self.batch_size = batch_size
        self.magnification = magnification
        self.split = split
        
    def load_dataset_paths(self, mode="train"):
        """Loads and parses the dataset paths with patient-wise splitting."""
        if not os.path.exists(self.data_path):
            print(f"Warning: Dataset path '{self.data_path}' does not exist.")
            return []
            
        all_images = []
        for r, d, files in os.walk(self.data_path):
            for file in files:
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    all_images.append(os.path.join(r, file))

        # Group images by patient
        patient_images = {}
        for path in all_images:
            normalized_path = path.replace("\\", "/")
            parts = normalized_path.split("/")
            
            # Determine class label (1.0 = positive, 0.0 = negative)
            label = 0.0
            if "1.png" in parts[-1] or "/1/" in normalized_path.lower() or "malignant" in normalized_path.lower():
                label = 1.0
            
            # Identify magnification
            img_mag = None
            for mag_opt in ["40X", "100X", "200X", "400X"]:
                if f"/{mag_opt}/" in f"/{normalized_path}/" or mag_opt.lower() in normalized_path.lower():
                    img_mag = mag_opt
                    break
            
            # Apply magnification filter if requested
            if self.magnification and img_mag and img_mag.lower() != self.magnification.lower():
                continue
                
            # Extract patient ID
            patient_id = "unknown"
            for part in parts:
                if part.startswith("SOB_"):
                    patient_id = part
                    break
            if patient_id == "unknown":
                root_part = self.data_path.replace("\\", "/").split("/")[-1]
                if root_part in parts:
                    root_idx = parts.index(root_part)
                    if root_idx + 1 < len(parts):
                        patient_id = parts[root_idx + 1]
                else:
                    if len(parts) >= 3:
                        patient_id = parts[-3]
                        
            if patient_id not in patient_images:
                patient_images[patient_id] = []
            patient_images[patient_id].append((path, label))
            
        # Perform patient-wise train/validation split
        patient_ids = sorted(list(patient_images.keys()))
        split_idx = int(self.split * len(patient_ids))
        selected_patients = patient_ids[:split_idx] if mode == "train" else patient_ids[split_idx:]
        
        dataset_paths = []
        for pid in selected_patients:
            dataset_paths.extend(patient_images[pid])
            
        return dataset_paths

    def make_tf_dataset(self, mode="train", image_size=(224, 224)):
        """Creates a tf.data.Dataset pipeline with augmentations."""
        paths_labels = self.load_dataset_paths(mode)
        if not paths_labels:
            # Return empty dummy dataset if no files found
            def dummy_gen():
                yield tf.zeros(image_size + (3,)), tf.zeros(())
            return tf.data.Dataset.from_generator(
                dummy_gen,
                output_signature=(
                    tf.TensorSpec(shape=image_size + (3,), dtype=tf.float32),
                    tf.TensorSpec(shape=(), dtype=tf.float32)
                )
            ).batch(self.batch_size)

        file_paths = [item[0] for item in paths_labels]
        labels = [item[1] for item in paths_labels]

        def load_and_preprocess(path, label):
            # Read and decode image
            img_raw = tf.io.read_file(path)
            img = tf.image.decode_image(img_raw, channels=3, expand_animations=False)
            img = tf.image.resize(img, image_size)
            
            # Augmentation for training
            if mode == "train":
                img = tf.image.random_flip_left_right(img)
                img = tf.image.random_flip_up_down(img)
                
            # Normalize to 0-1 range
            img = img / 255.0
            return img, label

        path_ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
        ds = path_ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        
        if mode == "train":
            ds = ds.shuffle(buffer_size=1000).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        else:
            ds = ds.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
            
        return ds

    def get_model(self, model_name="resnet"):
        """Loads model and sets up the classification head."""
        print(f"Initializing TF model: {model_name}")
        
        if model_name == "resnet":
            # Using Keras built-in ResNet50
            base_model = tf.keras.applications.ResNet50(
                include_top=False, weights="imagenet", input_shape=(224, 224, 3), pooling="avg"
            )
            inputs = tf.keras.Input(shape=(224, 224, 3))
            x = base_model(inputs)
            outputs = tf.keras.layers.Dense(1, activation=None)(x)
            model = tf.keras.Model(inputs, outputs)
            
        elif model_name == "vit":
            # Using custom Keras Vision Transformer
            model = create_vit_classifier(image_size=224, patch_size=16)
            
        elif model_name == "swin":
            # Using custom Keras Swin Transformer
            model = create_swin_classifier(image_size=224, patch_size=4)
            
        else:
            raise ValueError(f"Unsupported TF model type: {model_name}")
            
        return model

    def train_and_evaluate(self, model_name="resnet", epochs=5):
        """Compiles and trains the TensorFlow model."""
        train_ds = self.make_tf_dataset("train")
        val_ds = self.make_tf_dataset("valid")
        
        model = self.get_model(model_name)
        
        # Binary Classification Loss and Metrics
        loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)
        metrics = ["accuracy", tf.keras.metrics.AUC(name="auc")]
        
        model.compile(optimizer=optimizer, loss=loss_fn, metrics=metrics)
        
        print(f"Training {model_name}...")
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            verbose=1
        )
        return history

if __name__ == "__main__":
    # Dry-run execution
    print("Testing TensorFlow pipeline...")
    pipeline = TensorFlowBreastCancerPipeline(data_path="dummy_raw", batch_size=2)
    
    # Verify model initialization
    resnet = pipeline.get_model("resnet")
    resnet.summary()
    print("TensorFlow pipeline verification completed successfully!")
