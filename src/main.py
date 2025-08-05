import data_preparation
import model_definition
import training
import evaluation

if __name__ == '__main__':
    # データセットの準備
    data_url = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
    target_words = ['left', 'right', 'go', 'stop', 'back']
    data_dir = data_preparation.prepare_dataset(data_url)
    train_ds, val_ds, test_ds, label_encoder = data_preparation.create_tf_datasets(data_dir, target_words)

    # モデルの構築
    num_classes = len(label_encoder.classes_)
    model = model_definition.create_cnn_model(num_classes)
    model.summary()

    # モデルの訓練
    history = training.train_model(model, train_ds, val_ds, epochs=20)
    training.plot_training_history(history)

    # モデルの評価と推論
    evaluation.evaluate_model(model, test_ds)
    evaluation.predict_on_single_audio(model, test_ds, label_encoder)
