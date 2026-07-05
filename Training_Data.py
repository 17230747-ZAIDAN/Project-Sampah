import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# ==========================================
# 1. KONFIGURASI (Dataset O, R, & UR)
# ==========================================
# Pastikan folder O, R, dan UR berada di dalam folder TRAIN ini
PATH_DATA = 'TRAIN' 
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 20

# ==========================================
# 2. DATA AUGMENTATION (Fokus pada Geometri)
# ==========================================
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3, 
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2 # 20% untuk Validasi
)

train_generator = datagen.flow_from_directory(
    PATH_DATA, 
    target_size=IMG_SIZE, 
    batch_size=BATCH_SIZE, 
    class_mode='categorical', 
    subset='training'
)

val_generator = datagen.flow_from_directory(
    PATH_DATA, 
    target_size=IMG_SIZE, 
    batch_size=BATCH_SIZE, 
    class_mode='categorical', 
    subset='validation'
)

# Menampilkan urutan label (Penting untuk GUI nanti)
# Outputnya nanti otomatis akan menampilkan {'O': 0, 'R': 1, 'UR': 2}
print(f"Urutan Kelas: {train_generator.class_indices}")

# ==========================================
# 3. MEMBANGUN MODEL (3 Output: O, R, UR)
# ==========================================
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False 

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.GaussianNoise(0.15), 
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    # Otomatis menyesuaikan menjadi 3 output neuron sesuai jumlah folder
    layers.Dense(train_generator.num_classes, activation='softmax') 
])

# ==========================================
# 4. TRAINING TAHAP 1
# ==========================================
model.compile(optimizer=optimizers.Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

print("\n--- TAHAP 1: Training Top Layers ---")
history = model.fit(train_generator, epochs=INITIAL_EPOCHS, validation_data=val_generator)

# ==========================================
# 5. FINE-TUNING (TAHAP 2)
# ==========================================
base_model.trainable = True
for layer in base_model.layers[:-50]: # Unfreeze 50 layer terakhir
    layer.trainable = False

model.compile(
    optimizer=optimizers.RMSprop(learning_rate=0.00001), 
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callback untuk kestabilan
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
# Mengubah nama file penyimpanan agar sesuai dengan 3 kelas
checkpoint = callbacks.ModelCheckpoint('model_O_R_UR_best.h5', monitor='val_accuracy', save_best_only=True, mode='max')

print("\n--- TAHAP 2: Fine-Tuning 3 Kelas (O, R, UR) ---")
model.fit(
    train_generator,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=history.epoch[-1],
    validation_data=val_generator,
    callbacks=[early_stop, checkpoint]
)

print("\nSelesai! Model disimpan sebagai 'model_O_R_UR_best.h5'")