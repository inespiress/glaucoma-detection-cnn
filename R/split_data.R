# Importação de bibliotecas
library(keras)
library(tensorflow)
library(ggplot2)

# Diretório do dataset escolhido (por exemplo, ACRIMA)
acrima_dir <- "data/raw/Acrima"
drishti_dir <- "data/raw/Drishti-GS1"
rimone_dir <- "data/raw/Rim-One"
hrf_dir<- "data/raw/HRF"
origa_dir<- "data/raw/ORIGA-LIGHT"

# Diretório de saída para os dados divididos
data_split_dir <- "data/split_origa"
if (!dir.exists(data_split_dir)) {
  dir.create(data_split_dir, recursive = TRUE)
}

# Função para dividir os dados em treino, validação e teste
split_data_single <- function(src_dir, dest_dir) {
  set.seed(123) # Para resultados reproduzíveis
  
  # Obter imagens de glaucoma e normais
  glaucoma_images <- list.files(file.path(src_dir, "Glaucoma"), full.names = TRUE)
  normal_images <- list.files(file.path(src_dir, "Normal"), full.names = TRUE)
  
  if (length(glaucoma_images) < 10 || length(normal_images) < 10) {
    stop("Não há imagens suficientes para dividir.")
  }
  
  # Dividir imagens de glaucoma
  train_val_glaucoma_indices <- sample(seq_along(glaucoma_images), size = floor(0.8 * length(glaucoma_images)))
  train_glaucoma_images <- glaucoma_images[train_val_glaucoma_indices]
  temp_glaucoma_images <- glaucoma_images[-train_val_glaucoma_indices]
  
  val_glaucoma_indices <- sample(seq_along(temp_glaucoma_images), size = floor(0.5 * length(temp_glaucoma_images)))
  val_glaucoma_images <- temp_glaucoma_images[val_glaucoma_indices]
  test_glaucoma_images <- temp_glaucoma_images[-val_glaucoma_indices]
  
  # Dividir imagens normais
  train_val_normal_indices <- sample(seq_along(normal_images), size = floor(0.8 * length(normal_images)))
  train_normal_images <- normal_images[train_val_normal_indices]
  temp_normal_images <- normal_images[-train_val_normal_indices]
  
  val_normal_indices <- sample(seq_along(temp_normal_images), size = floor(0.5 * length(temp_normal_images)))
  val_normal_images <- temp_normal_images[val_normal_indices]
  test_normal_images <- temp_normal_images[-val_normal_indices]
  
  # Função para copiar imagens para o diretório de destino
  copy_images <- function(image_set, set_name) {
    set_glaucoma_dir <- file.path(dest_dir, set_name, 'glaucoma')
    set_normal_dir <- file.path(dest_dir, set_name, 'normal')
    dir.create(set_glaucoma_dir, recursive = TRUE, showWarnings = FALSE)
    dir.create(set_normal_dir, recursive = TRUE, showWarnings = FALSE)
    
    file.copy(image_set[[1]], set_glaucoma_dir, overwrite = TRUE)
    file.copy(image_set[[2]], set_normal_dir, overwrite = TRUE)
  }
  
  # Copiar imagens para diretórios de treino, validação e teste
  copy_images(list(train_glaucoma_images, train_normal_images), 'train')
  copy_images(list(val_glaucoma_images, val_normal_images), 'val')
  copy_images(list(test_glaucoma_images, test_normal_images), 'test')
}

# Chamada da função para o dataset
split_data_single(origa_dir, data_split_dir)

# Verificar se as imagens foram copiadas corretamente
print(list.files(file.path(data_split_dir, "train/glaucoma")))
print(list.files(file.path(data_split_dir, "val/glaucoma")))
print(list.files(file.path(data_split_dir, "test/glaucoma")))

print(list.files(file.path(data_split_dir, "train/normal")))
print(list.files(file.path(data_split_dir, "val/normal")))
print(list.files(file.path(data_split_dir, "test/normal")))

