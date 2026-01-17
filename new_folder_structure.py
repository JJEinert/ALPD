import os
import random
import shutil

# =========================
# Pfade
# =========================
BASE_DIR = r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_First_Tryouts\dataset_YOLO_oriented_bb"

IMG_SRC = r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_Platesmania\Synthetic_LP_Images"  # Originalbilder
LBL_SRC = r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_Platesmania\YOLO_oriented_bb\labels\train" # Originallabels

# =========================
# Zielordner erstellen
# =========================
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(IMG_SRC, split), exist_ok=True)
    os.makedirs(os.path.join(LBL_SRC, split), exist_ok=True)

# =========================
# Alle Bilder sammeln
# =========================
images = [f for f in os.listdir(IMG_SRC) if f.lower().endswith((".jpg", ".png", ".jpeg"))]

random.shuffle(images)

n_total = len(images)
n_train = int(0.8 * n_total)
n_val = int(0.1 * n_total)
n_test = n_total - n_train - n_val

train_imgs = images[:n_train]
val_imgs = images[n_train:n_train + n_val]
test_imgs = images[n_train + n_val:]

# =========================
# Kopierfunktion
# =========================
def copy_files(img_list, split):
    for img_name in img_list:
        label_name = os.path.splitext(img_name)[0] + ".txt"

        img_src_path = os.path.join(IMG_SRC, img_name)
        lbl_src_path = os.path.join(LBL_SRC, label_name)

        img_dst_path = os.path.join(BASE_DIR, "images", split, img_name)
        lbl_dst_path = os.path.join(BASE_DIR, "labels", split, label_name)

        if os.path.exists(lbl_src_path):
            shutil.copy2(img_src_path, img_dst_path)
            shutil.copy2(lbl_src_path, lbl_dst_path)
        else:
            print(f"⚠️ Label fehlt für: {img_name}")

# =========================
# Dateien kopieren
# =========================
copy_files(train_imgs, "train")
copy_files(val_imgs, "val")
copy_files(val_imgs, "test")

print("Dataset erfolgreich in 80-10-10 gesplittet")
print(f"Train: {len(train_imgs)}  | Val: {len(val_imgs)}  | Test: {len(test_imgs)}")