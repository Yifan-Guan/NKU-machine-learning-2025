import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import numpy as np
from ReadData import read_data, generate_new_data

def build_1d_cnn(input_shape=(256, 1), num_classes=10):
    """构建1D卷积神经网络"""
    model = models.Sequential([
        # 第一卷积块
        layers.Conv1D(64, kernel_size=5, activation='relu', 
                     input_shape=input_shape,
                     kernel_regularizer=regularizers.l2(0.01)),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),
        
        # 第二卷积块
        layers.Conv1D(128, kernel_size=3, activation='relu',
                     kernel_regularizer=regularizers.l2(0.01)),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),
        layers.Dropout(0.3),
        
        # 第三卷积块
        layers.Conv1D(256, kernel_size=3, activation='relu'),
        layers.GlobalMaxPooling1D(),  # 替代Flatten，更适合序列数据
        
        # 分类器
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def train_model(model, X_train, y_train, X_val=None, y_val=None):
    """编译并训练模型"""
    # 编译模型
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')]
    )
    
    # 回调函数
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    ]
    
    # 训练模型
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=64,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def main():
    # 生成数据
    data = read_data('semeion.data')
    augmented_data = generate_new_data(data)
    combined_data = np.vstack((data, augmented_data))
    X = combined_data[:, :-10]
    y = combined_data[:, -10:]
    print("输入数据形状:", X.shape)
    print("标签数据形状:", y.shape)
    
    # 构建模型
    model = build_1d_cnn()
    model.summary()  # 打印模型结构
    
    # 训练模型
    trained_model, history = train_model(model, X, y)
    
    # 评估模型（使用模拟测试数据）
    X_test, y_test = generate_sample_data(num_samples=500)
    test_loss, test_acc, test_precision, test_recall = trained_model.evaluate(X_test, y_test)
    print(f"\n测试结果: 准确率={test_acc:.4f}, 精确率={test_precision:.4f}, 召回率={test_recall:.4f}")

if __name__ == "__main__":
    main()