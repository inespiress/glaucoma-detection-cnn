library(keras)
library(tensorflow)
library(ggplot2)
library(pheatmap)

# Caminhos para os dados
train_dir <- "data/split_hrf/train"
val_dir <- "data/split_hrf/val"
test_dir <- "data/split_hrf/test"

# Tamanho das imagens e batch size
image_size <- 256
batch_size <- 32

# Data augmentation mais forte
datagen <- image_data_generator(
  rescale = 1/255,
  shear_range = 0.2,
  zoom_range = 0.2,
  horizontal_flip = TRUE,
  rotation_range = 20,  # Small rotations
  width_shift_range = 0.2,
  height_shift_range = 0.2,
  brightness_range = c(0.9, 1.1)
)

train_generator <- flow_images_from_directory(
  directory = train_dir,
  target_size = c(image_size, image_size),
  batch_size = batch_size,
  class_mode = "categorical",
  shuffle = TRUE,
  generator = datagen
)

val_generator <- flow_images_from_directory(
  directory = val_dir,
  target_size = c(image_size, image_size),
  batch_size = batch_size,
  class_mode = "categorical",
  shuffle = FALSE,
  generator = image_data_generator(rescale = 1/255)
)

test_generator <- flow_images_from_directory(
  directory = test_dir,
  target_size = c(image_size, image_size),
  batch_size = batch_size,
  class_mode = "categorical",
  shuffle = FALSE,
  generator = image_data_generator(rescale = 1/255)
)

library(keras)

# Criar o modelo
model <- keras_model_sequential() %>%
  layer_conv_2d(filters = 32, kernel_size = c(3, 3), activation = "relu", input_shape = c(256, 256, 3)) %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>%
  layer_conv_2d(filters = 32, kernel_size = c(3, 3), activation = "relu") %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>%
  layer_flatten() %>%
  layer_dense(units = 256, activation = "relu", kernel_regularizer = regularizer_l2(0.01)) %>%
  layer_batch_normalization() %>%
  layer_dropout(rate = 0.25) %>%
  layer_dense(units = 128, activation = "relu", kernel_regularizer = regularizer_l2(0.01)) %>%
  layer_dropout(rate = 0.25) %>%
  layer_dense(units = 2, activation = "softmax")

# Compilar o modelo
model %>% compile(
  optimizer = optimizer_adam(learning_rate = 0.0005),
  loss = "categorical_crossentropy",
  metrics = c("accuracy")
)


# Resumo do modelo
summary(model)

# Callbacks
early_stopping <- callback_early_stopping(
  monitor = "val_loss",
  patience = 3
)
reduce_lr <- callback_reduce_lr_on_plateau(
  monitor = "val_loss",
  factor = 0.5,
  patience = 5,
  min_lr = 0.00001
)

# Treinar o modelo
history <- model$fit(
  x = train_generator,
  epochs = as.integer(30),
  steps_per_epoch = as.integer(train_generator$samples / train_generator$batch_size),
  validation_data = val_generator,
  validation_steps = as.integer(val_generator$samples / val_generator$batch_size),
  callbacks = list(early_stopping, reduce_lr)
)

# Avaliar o modelo no conjunto de teste
score <- model %>% evaluate(test_generator)

#---PLOTS--------------------------------------------------------------------

# Fazer predições no conjunto de teste
predictions <- model %>% predict(test_generator)

# Converter as predições para classes
predicted_classes <- apply(predictions, 1, which.max) - 1

test_labels <- test_generator$classes

if (length(predicted_classes) != length(test_labels)) {
  stop("Os comprimentos de predicted_classes e test_labels não são iguais!")
}

conf_matrix <- table(Predicted = predicted_classes, Actual = test_labels)
print(conf_matrix)

conf_matrix_plot <- as.matrix(conf_matrix)

pheatmap(conf_matrix_plot, 
         display_numbers = TRUE,
         color = colorRampPalette(c("white", "blue"))(50), 
         main = "Confusion Matrix",
         cluster_rows = FALSE,
         cluster_cols = FALSE)

train_accuracy <- history$history$accuracy
val_accuracy <- history$history$val_accuracy
train_loss <- history$history$loss
val_loss <- history$history$val_loss
epochs <- seq(1, length(train_accuracy))

accuracy_plot <- ggplot() +
  geom_line(aes(x = epochs, y = train_accuracy, color = "Train Accuracy")) +
  geom_line(aes(x = epochs, y = val_accuracy, color = "Validation Accuracy")) +
  labs(title = "Model Accuracy", x = "Epochs", y = "Accuracy") +
  theme_minimal() +
  scale_color_manual(values = c("Train Accuracy" = "blue", "Validation Accuracy" = "red")) +
  theme(legend.title = element_blank())

loss_plot <- ggplot() +
  geom_line(aes(x = epochs, y = train_loss, color = "Train Loss")) +
  geom_line(aes(x = epochs, y = val_loss, color = "Validation Loss")) +
  labs(title = "Model Loss", x = "Epochs", y = "Loss") +
  theme_minimal() +
  scale_color_manual(values = c("Train Loss" = "blue", "Validation Loss" = "red")) +
  theme(legend.title = element_blank())

#---METRICS--------------------------------------------------------------------------------------
print(accuracy_plot)
print(loss_plot)

cat("Train Accuracy:", history$history$accuracy[length(history$history$accuracy)], 
    "Validation Accuracy:", history$history$val_accuracy[length(history$history$val_accuracy)],
    "Train Loss:", history$history$loss[length(history$history$loss)], 
    "Validation Loss:", history$history$val_loss[length(history$history$val_loss)], "\n")

cat("Test - Loss:", score[[1]], "Accuracy:", score[[2]], "\n")

#---FEATURES-------------------------------------------------------------------------------------
# Obter os pesos da primeira camada convolucional
layer_weights <- model$layers[[1]]$get_weights()

# Extração dos filtros (kernels)
kernels <- layer_weights[[1]]  # Os pesos são armazenados como uma lista

# Normalizar os valores para [0, 1]
normalized_kernels <- (kernels - min(kernels)) / (max(kernels) - min(kernels))

# Visualizar os filtros
par(mfrow = c(4, 8))  # Ajustar para o número de filtros
for (i in 1:dim(normalized_kernels)[4]) {
  image(
    t(normalized_kernels[, , 1, i]),
    col = gray.colors(256),
    axes = FALSE,
    main = paste("Kernel", i)
  )
}





library(magick)
library(keras)

# Caminho para a imagem
img_path <- "data/split_hrf/test/normal/train-24385.png"

# Carregar e preprocessar a imagem
img <- image_load(img_path, target_size = c(256, 256)) %>%
  image_to_array() %>%
  `/`(255)  # Normalizar os valores para [0, 1]

# Expandir a dimensão para ser compatível com o modelo
img <- array_reshape(img, c(1, dim(img)))

# Modelo intermediário para extrair feature maps
intermediate_layer_model <- keras_model(inputs = model$input, 
                                        outputs = model$layers[[2]]$output)

# Gerar os feature maps
feature_maps <- predict(intermediate_layer_model, img)

# Visualizar os feature maps
par(mfrow = c(4, 8))  # Ajuste o layout para o número de mapas de características
for (i in 1:dim(feature_maps)[4]) {
  image(
    t(feature_maps[1, , , i]),  # Transpor para exibição correta
    col = gray.colors(256),
    axes = FALSE,
    main = paste("Feature Map", i)
  )
}
