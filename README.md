# Natural scenes cnn regularization - Intel Image Classification

Projet de classification d'images sur le jeu de donnees **Intel Image Classification** avec **TensorFlow** sur **Google Colab** (GPU T4).

## Presentation du projet

L'objectif est de classifier des images en **6 classes** :
- `buildings` (0)
- `forest` (1)
- `glacier` (2)
- `mountain` (3)
- `sea` (4)
- `street` (5)

Le dataset complet compte environ **24 000 images** :
- **14 034 images** labellisees pour l'entrainement (`seg_train`)
- **3 000 images** labellisees pour le test (`seg_test`)
- **7 301 images** non labellisees dans `seg_pred` (non utilisees dans ce projet)

## Apercu rapide des resultats (captures d'ecran)

### 1. Repartition des images par classe (train et test)
![Repartition des images par classe](captures/01_repartition_classes.png)

### 2. Exemples d'images par categorie
![Exemples d'images par classe](captures/02_exemples_images.png)

### 3. Resultats du modele et evaluation
![Resultats du modele matrix](captures/03_resultats_modele_confusion_matrix.png.png)
![Resultats du modele curves](captures/03_resultats_modele_curves.png)

## Structure du depot

- `notebook.ipynb` : notebook Google Colab contenant l'import des donnees, l'exploration et la suite du projet.
- `captures/` : dossier a creer pour stocker les captures d'ecran (`01_gpu_et_chargement.png`, `02_repartition_classes.png`, `03_exemples_images.png`, `04_resultats_modele.png`).

## Execution

1. Ouvrir le notebook dans **Google Colab** avec un accelerateur **GPU** active.
2. Placer `intel-image-classification.zip` dans `MyDrive` sur Google Drive.
3. Executer les cellules dans l'ordre (la graine aleatoire est fixee avec `tf.keras.utils.set_random_seed(42)`).
