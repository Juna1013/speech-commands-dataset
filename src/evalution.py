import numpy as np
import tensorflow as tf
import librosa.display
import matplotlib.pyplot as plt

def evaluate_model(model, test_ds):
    loss, accuracy = model.evaluate(test_ds)
    print(f"テストデータでの損失: {loss:.4f}")
    print(f"テストデータでの精度: {accuracy:.4f}")

def predict_on_single_audio(model, test_ds, label_encoder):
    for spec, label in test_ds.take(1):
        sample_spectrogram = spec[0]
        true_label = label[0]

        predictions = model.predict(tf.expand_dims(sample_spectrogram, axis=0))
        predicted_label_index = np.argmax(predictions[0])
        predicted_word = label_encoder.inverse_transform([predicted_label_index])[0]
        true_word = label_encoder.inverse_transform([true_label.numpy()])[0]

        print(f"\n真の単語: {true_word}")
        print(f"予測された単語: {predicted_word}")
        print(f"予測確率: {predictions[0][predicted_label_index]:.4f}")

        plt.figure(figsize=(10, 4))
        librosa.display.specshow(sample_spectrogram[:, :, 0].numpy(), sr=16000, x_axis='time', y_axis='mel')
        plt.colorbar(format='%+2.0f dB')
        plt.title(f'Predicted: {predicted_word}, True: {true_word}')
        plt.tight_layout()
        plt.show()
