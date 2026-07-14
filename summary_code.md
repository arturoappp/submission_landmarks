# Landmark Classifier — Project Summary

## Idea General

Clasificador CNN que, dada una foto, predice en cuál de **50 landmarks famosos** fue tomada (Torre Eiffel, Monumento a Washington, etc.). Resuelve el problema de etiquetar automáticamente fotos sin datos GPS.

El proyecto se resuelve en **3 notebooks secuenciales**, apoyados en un paquete reutilizable en `src/`. La lógica pesada (entrenar, cargar datos, definir modelos) vive en `src/` como funciones y clases probadas con pytest; los notebooks solo las orquestan y muestran resultados.

---

## Flujo de Ejecución

```
Notebook Parte 1 → Parte 2 → Parte 3
```

Cada notebook importa funciones desde `src/` en sus primeras celdas. El arranque de cualquier entrenamiento es siempre el mismo trío:

```
cargar datos (data.py) → definir modelo (model.py | transfer.py) → entrenar (train.py + optimization.py)
```

---

## Módulos de `src/` (el núcleo)

### `data.py` — Preparación de datos

- **Función principal:** `get_data_loaders(batch_size, valid_size, num_workers, limit)`
- Lee imágenes de `landmark_images/` (train/test), aplica transformaciones (resize → crop → tensor → normalize) y las empaqueta en `DataLoader` de PyTorch
- **Data augmentation** en train: `RandomCrop(224)`, `RandomHorizontalFlip`
- **Validación/Test:** `CenterCrop(224)` sin augmentation
- La media/std del dataset se cachean en `mean_and_std.pt`
- Incluye `visualize_one_batch()` para confirmar etiquetas visualmente

### `model.py` — CNN desde cero (Parte 1)

- **Clase:** `MyModel(nn.Module)`
- **Arquitectura:**
  ```
  Input (3×224×224)
    → 5× [Conv2d → BatchNorm → ReLU → MaxPool2d]
       Canales: 3 → 32 → 64 → 128 → 256 → 256
    → AdaptiveAvgPool2d(1,1)
    → Flatten → Dropout(0.7) → Linear(256→512) → ReLU → Dropout(0.7) → Linear(512→50)
  ```
- **Dropout alto (0.7)** para evitar sobreajuste en un dataset pequeño
- `AdaptiveAvgPool` permite aceptar cualquier tamaño de input

### `optimization.py` — Loss y optimizador

- `get_loss()` → `CrossEntropyLoss` (estándar para clasificación multiclase)
- `get_optimizer(model, optimizer, lr, momentum, weight_decay)` → SGD o Adam
- El optimizador aplica descenso de gradiente para ajustar los pesos del modelo

### `train.py` — Bucle de entrenamiento

- `train_one_epoch()` — una pasada completa: predice → calcula loss → `backward()` → `optimizer.step()`
- `valid_one_epoch()` — evalúa en validación sin actualizar pesos
- `optimize()` — orquesta épocas, guarda el mejor modelo cuando validation loss mejora >1%, usa `ReduceLROnPlateau` (factor=0.1, patience=3)
- `one_epoch_test()` — mide precisión final en test

### `transfer.py` — Transfer Learning (Parte 2)

- **Función:** `get_model_transfer_learning(model_name="resnet18", n_classes=50)`
- Descarga ResNet-18 preentrenado en ImageNet
- **Congela** todos los pesos del backbone
- Reemplaza la última capa FC: `Linear(512, 50)` (solo esta se entrena)
- Alcanza ≥60% de precisión mucho más rápido que la CNN desde cero

### `predictor.py` — Empaquetado para producción

- **Clase:** `Predictor(nn.Module)` — envoltorio que combina modelo + transformaciones
- `forward()`: imagen cruda → transforms → modelo → softmax → probabilidades por clase
- Se exporta con **TorchScript** (`torch.jit.script`) a archivos `*_exported.pt`
- Los exports son autocontenidos: se cargan con `torch.jit.load()` sin necesitar el código original

### `helpers.py` — Utilidades

- `compute_mean_and_std()` — calcula y cachea normalización del dataset
- `download_and_extract()` — descarga el dataset desde S3 de Udacity
- `setup_env()` — fija semillas aleatorias para reproducibilidad
- `after_subplot()`, `plot_confusion_matrix()` — visualización

---

## Los Tres Notebooks

### Parte 1: CNN from Scratch (`Project_Landmarks_Part1_CNNfromScratch`)

- Carga datos con `get_data_loaders`
- Instancia `MyModel`, entrena con `optimize`
- **Resultado:** 60% precisión en test (supera el mínimo de 50%)
- Exporta a `checkpoints/original_exported.pt`
- Incluye preguntas conceptuales (justificación de arquitectura, etc.)

### Parte 2: Transfer Learning (`Project_Landmarks_Part2_TransferLearning`)

- Reutiliza los mismos data loaders
- Crea modelo con `get_model_transfer_learning("resnet18", 50)`
- Entrena solo la capa final
- **Resultado:** supera 60% precisión (`assert accuracy > 0.60` pasó)
- Exporta a `checkpoints/transfer_exported.pt`

### Parte 3: App (`Project_Landmarks_Part3_App`)

- Carga el modelo exportado con `torch.jit.load("checkpoints/transfer_exported.pt")`
- Widget interactivo (`ipywidgets.FileUpload`) para subir fotos
- Muestra las **top-5 clases más probables** con probabilidades
- Demostración: predijo correctamente el Monumento a Washington

---

## Flujo Completo (Diagrama)

```
landmark_images/
       │
       ▼
    data.py ──── tensores normalizados + DataLoaders
       │
       ▼
  model.py (Parte 1)  ó  transfer.py (Parte 2)
       │
       ▼
  train.py + optimization.py ──── entrena, valida, guarda mejor modelo
       │
       ▼
  predictor.py ──── empaqueta modelo + preprocesamiento
       │
       ▼
  *_exported.pt (TorchScript) ──── archivo portable
       │
       ▼
  App (Parte 3) ──── carga el export y predice sobre imágenes nuevas
```

---

## Checkpoints Guardados

| Archivo | Tamaño | Descripción |
|---|---|---|
| `best_val_loss.pt` | ~4.4 MB | Mejor modelo custom (state_dict) |
| `model_transfer.pt` | ~42.8 MB | Mejor modelo transfer learning (state_dict) |
| `original_exported.pt` | ~4.4 MB | Modelo custom exportado (TorchScript) |
| `transfer_exported.pt` | ~42.9 MB | Transfer learning exportado (TorchScript) |

## Testing

El código de `src/` está probado con **pytest** (tests inline en cada módulo). Los 18 tests verifican que:

- Los data loaders devuelvan tensores del shape correcto (224×224)
- Los modelos produzcan salidas del tamaño esperado (batch_size × n_classes)
- La loss sea `CrossEntropyLoss`
- Los optimizadores respeten los hiperparámetros configurados
- El `Predictor` devuelva probabilidades que sumen 1.0
- El entrenamiento no produzca NaN

## Stack Técnico

- **PyTorch 2.8** + **TorchVision 0.23**
- **CUDA 12.8** (GPU: NVIDIA RTX 3060 Ti, 8 GB VRAM)
- **livelossplot** para visualización de entrenamiento en vivo
- **Jupyter** para notebooks interactivos
- **Dataset:** subconjunto del Google Landmarks Dataset v2 (50 clases)

## Estado del Proyecto

**SUBMITTED** ✅ — Proyecto enviado y aprobado.
