import os
import random
import shutil


# Pfade
base_dir = r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_First_Tryouts\dataset_YOLO_oriented_bb_new"

img_src = r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_Platesmania\Synthetic_LP_Images"  # Originalbilder
lbl_src = r"C:\Users\Hanyu\Documents\Master_Aalen\Masterarbeit\MA_ALPR_Code\ALPR_Platesmania\YOLO_oriented_bb\labels" # Originallabels

# Konfiguration
splits = ["train", "val", "test"]
train_ratio = 0.8
val_ratio = 0.1
random_seed = 42  # reproduzierbar

# Ordnerstruktur erstellen
def create_folder_structure():
    for split in splits:
        os.makedirs(os.path.join(base_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "labels", split), exist_ok=True)
    print("Ordnerstruktur erstellt")


# Alle Bilder sammeln
def get_all_images():
    images = [
        f for f in os.listdir(img_src)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    return images

# Datenset splitten
def split_dataset(images):
    random.seed(random_seed)
    random.shuffle(images)

    n_total = len(images)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)
    n_test = n_total - n_train - n_val

    train_imgs = images[:n_train]
    val_imgs = images[n_train:n_train + n_val]
    test_imgs = images[n_train + n_val:]

    return train_imgs, val_imgs, test_imgs


# Kopierfunktion
def copy_files(img_list, split):
    for img_name in img_list:
        label_name = os.path.splitext(img_name)[0] + ".txt"

        img_src_path = os.path.join(img_src, img_name)
        lbl_src_path = os.path.join(lbl_src, label_name)

        img_dst_path = os.path.join(base_dir, "images", split, img_name)
        lbl_dst_path = os.path.join(base_dir, "labels", split, label_name)

        if os.path.exists(lbl_src_path):
            shutil.copy2(img_src_path, img_dst_path)
            shutil.copy2(lbl_src_path, lbl_dst_path)
        else:
            print(f"⚠️ Label fehlt für: {img_name}")


# Dateien kopieren
def copy_files(img_list, split):
    copied = 0
    skipped = 0

    for img_name in img_list:
        label_name = os.path.splitext(img_name)[0] + ".txt"

        img_src_path = os.path.join(img_src, img_name)
        lbl_src_path = os.path.join(lbl_src, label_name)

        img_dst_path = os.path.join(base_dir, "images", split, img_name)
        lbl_dst_path = os.path.join(base_dir, "labels", split, label_name)

        # Existenzprüfung
        if not os.path.exists(img_src_path):
            print(f"Bild fehlt: {img_name}")
            skipped += 1
            continue

        if not os.path.exists(lbl_src_path):
            print(f"Label fehlt für: {img_name}")
            skipped += 1
            continue

        shutil.copy2(img_src_path, img_dst_path)
        shutil.copy2(lbl_src_path, lbl_dst_path)
        copied += 1

    print(f"{split} → Kopiert: {copied} | Übersprungen: {skipped}")

# Hauptprogramm
def main():
    print("Starte Dataset-Split...")

    create_folder_structure()

    images = get_all_images()
    print(f"Gefundene Bilder: {len(images)}")

    train_imgs, val_imgs, test_imgs = split_dataset(images)

    copy_files(train_imgs, "train")
    copy_files(val_imgs, "val")
    copy_files(test_imgs, "test")

    print("\nDataset erfolgreich gesplittet (80-10-10)")
    print(f"Train: {len(train_imgs)}")
    print(f"Val:   {len(val_imgs)}")
    print(f"Test:  {len(test_imgs)}")


if __name__ == "__main__":
    main()