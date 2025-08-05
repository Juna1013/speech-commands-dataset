import tensorflow as tf
import os
import tarfile
import numpy as np
import librosa
import librosa.display
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def prepare_dataset(data_url, cache_dir='./', cache_subdir='speech_commands'):
    # データセットのダウンロードと展開
    _DATA_URL = data_url
    _DATA_DIR = tf.keras.utils.get_file(
        'speech_commands_v0.02.tar.gz',
        origin=_DATA_URL,
        extract=True,
        cache_dir=cache_dir,
        cache_subdir=cache_subdir
    )
    
    data_dir = os.path.join(os.path.dirname(_DATA_DIR), 'speech_commands_v0_extracted')
    print(f"データセットのパス: {data_dir}")
    return data_dir

def load_audio_file(file_path):
    # 音声ファイルからメルスペクトログラムを抽出
    audio, sr = librosa.load(file_path, sr=16000)
    if len(audio) < 16000:
        audio = np.pad(audio, (0, max(0, 16000 - len(audio))), "constant")
    else:
        audio = audio[:16000]
    
    spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128, fmax=8000)
    spectrogram = librosa.power_to_db(spectrogram, ref=np.max)
    return spectrogram

def process_path(file_path, label):
    spectrogram = tf.numpy_function(load_audio_file, [file_path], tf.float32)
    spectrogram.set_shape((128, 32))
    spectrogram = tf.expand_dims(spectrogram, -1)
    return spectrogram, label

def create_tf_datasets(data_dir, target_words):
    all_files = []
    all_labels = []

    if not os.path.exists(data_dir):
        print(f"ディレクトリが見つかりません: {data_dir}")
        return None, None, None, None

    for label_name in os.listdir(data_dir):
        label_path = os.path.join(data_dir, label_name)
        if os.path.isdir(label_path) and label_name in target_words:
            for audio_file in os.listdir(label_path):
                if audio_file.endswith('.wav'):
                    file_path = os.path.join(label_path, audio_file)
                    all_files.append(file_path)
                    all_labels.append(label_name)

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(all_labels)
    num_classes = len(label_encoder.classes_)
    
    X_train_files, X_test_files, y_train, y_test = train_test_split(all_files, encoded_labels, test_size=0.2, random_state=42, stratify=encoded_labels)
    X_train_files, X_val_files, y_train, y_val = train_test_split(X_train_files, y_train, test_size=0.25, random_state=42, stratify=y_train)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = tf.data.Dataset.from_tensor_slices((X_train_files, y_train))
    train_ds = train_ds.map(process_path, num_parallel_calls=AUTOTUNE).shuffle(buffer_size=1024).batch(32).prefetch(AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((X_val_files, y_val))
    val_ds = val_ds.map(process_path, num_parallel_calls=AUTOTUNE).batch(32).prefetch(AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((X_test_files, y_test))
    test_ds = test_ds.map(process_path, num_parallel_calls=AUTOTUNE).batch(32).prefetch(AUTOTUNE)
    
    return train_ds, val_ds, test_ds, label_encoder

if __name__ == '__main__':
    data_url = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
    data_dir = prepare_dataset(data_url)
    target_words = ['left', 'right', 'go', 'stop', 'back']
    train_ds, val_ds, test_ds, label_encoder = create_tf_datasets(data_dir, target_words)
    
    if train_ds:
        print(f"訓練データ数: {len(list(train_ds.unbatch()))}")
        print(f"検証データ数: {len(list(val_ds.unbatch()))}")
        print(f"テストデータ数: {len(list(test_ds.unbatch()))}")
