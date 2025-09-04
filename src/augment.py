# augment.py

import os
import cv2
import random
import shutil
import concurrent.futures
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm


class YOLOAugmentor:
    def __init__(self, input_path, output_path, augment_pipeline):
        """
        Args:
            input_path (str): Path to original dataset
            output_path (str): Path to save augmented dataset
            augment_pipeline (albumentations.Compose): Albumentations pipeline
        """
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.augment_pipeline = augment_pipeline

        os.makedirs(self.output_path, exist_ok=True)


    # ====================================================
    # Helpers
    # ====================================================
    @staticmethod
    def read_yolo_annotation(txt_file):
        with open(txt_file, 'r') as f:
            lines = f.readlines()
        return [list(map(float, line.strip().split())) for line in lines]

    @staticmethod
    def save_yolo_annotation(txt_file, annotations):
        with open(txt_file, 'w') as f:
            for ann in annotations:
                f.write(" ".join(map(str, ann)) + "\n")

    @staticmethod
    def yolo_to_pixels(bbox, img_w, img_h):
        x_center, y_center, bw, bh = bbox
        x1 = int((x_center - bw/2) * img_w)
        y1 = int((y_center - bh/2) * img_h)
        x2 = int((x_center + bw/2) * img_w)
        y2 = int((y_center + bh/2) * img_h)
        return x1, y1, x2, y2

    @classmethod
    def visualize_sample(cls, image_path, label_path):
        image = cv2.imread(str(image_path))
        if image is None or not Path(label_path).exists():
            return None

        h, w, _ = image.shape
        bboxes_data = cls.read_yolo_annotation(label_path)
        if not bboxes_data:
            return None

        bboxes = [ann[1:] for ann in bboxes_data]
        class_labels = [int(ann[0]) for ann in bboxes_data]

        img = image.copy()
        for bbox, label in zip(bboxes, class_labels):
            x1, y1, x2, y2 = cls.yolo_to_pixels(bbox, w, h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(img, str(label), (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def visualize_augmentations(self, num_samples=5):
        """
        Visualize original vs augmented samples in a cleaner grid layout.
        """
        import matplotlib.pyplot as plt
        import random

        segments = ['train', 'valid', 'test']
        pairs = []

        # Collect sample pairs (original, augmented, labels)
        for segment in segments:
            img_dir = self.output_path / segment / "images"
            lbl_dir = self.output_path / segment / "labels"
            if not img_dir.exists():
                continue

            orig_files = [f for f in img_dir.glob("*.jpg") if "_aug" not in f.stem]
            if not orig_files:
                orig_files = [f for f in img_dir.glob("*.png") if "_aug" not in f.stem]
            if not orig_files:
                continue

            samples = random.sample(orig_files, min(num_samples, len(orig_files)))
            for img_path in samples:
                base_name = img_path.stem
                lbl_path = lbl_dir / f"{base_name}.txt"

                aug_img_path = img_dir / f"{base_name}_aug0.jpg"
                if not aug_img_path.exists():
                    aug_img_path = img_dir / f"{base_name}_aug0.png"
                aug_lbl_path = lbl_dir / f"{base_name}_aug0.txt"

                if aug_img_path.exists() and aug_lbl_path.exists():
                    pairs.append((segment, base_name, img_path, lbl_path, aug_img_path, aug_lbl_path))

        # Create grid: num_samples rows, 2 cols (Original / Augmented)
        rows = len(pairs)
        fig, axes = plt.subplots(rows, 2, figsize=(16, rows * 5))

        if rows == 1:  # Handle case when only one sample exists
            axes = [axes]

        for i, (segment, base_name, orig_img, orig_lbl, aug_img, aug_lbl) in enumerate(pairs):
            orig_vis = self.visualize_sample(orig_img, orig_lbl)
            aug_vis = self.visualize_sample(aug_img, aug_lbl)
            if orig_vis is None or aug_vis is None:
                continue

            # Original
            axes[i][0].imshow(orig_vis)
            axes[i][0].set_title(f"Original\n{segment}/{base_name}", fontsize=12, pad=14)
            axes[i][0].axis("off")

            # Augmented
            axes[i][1].imshow(aug_vis)
            axes[i][1].set_title(f"Augmented\n{segment}/{base_name}_aug0", fontsize=12, pad=10)
            axes[i][1].axis("off")

        plt.tight_layout(h_pad=2.0, w_pad=4.0)  # Add padding between plots
        plt.show()


    # ====================================================
    # Augmentation
    # ====================================================
    def augment_segment(self, segment, n_copies):
        seg_in_img = self.input_path / segment / "images"
        seg_in_lbl = self.input_path / segment / "labels"
        seg_out_img = self.output_path / segment / "images"
        seg_out_lbl = self.output_path / segment / "labels"
        seg_out_img.mkdir(parents=True, exist_ok=True)
        seg_out_lbl.mkdir(parents=True, exist_ok=True)

        img_files = list(seg_in_img.glob("*.jpg")) + list(seg_in_img.glob("*.png"))
        total_ops = len(img_files) * (n_copies + 1)

        progress_bar_format = "{bar} {desc}: {percentage:3.0f}%  {n_fmt}/{total_fmt} [{elapsed}<{remaining}]"
        with tqdm(total=total_ops, desc=f"Augmenting {segment}",
                  unit="files", bar_format=progress_bar_format) as pbar:

            for img_path in img_files:
                lbl_path = seg_in_lbl / (img_path.stem + ".txt")
                if not lbl_path.exists():
                    pbar.update(n_copies + 1)
                    continue

                image = cv2.imread(str(img_path))
                if image is None:
                    pbar.update(n_copies + 1)
                    continue

                bboxes_data = self.read_yolo_annotation(lbl_path)
                if not bboxes_data:
                    pbar.update(n_copies + 1)
                    continue

                bboxes = [ann[1:] for ann in bboxes_data]
                labels = [int(ann[0]) for ann in bboxes_data]

                # Copy original
                shutil.copy(img_path, seg_out_img / img_path.name)
                shutil.copy(lbl_path, seg_out_lbl / lbl_path.name)
                pbar.update(1)

                # Augmentations
                for i in range(n_copies):
                    transformed = self.augment_pipeline(image=image, bboxes=bboxes, class_labels=labels)
                    new_img = transformed["image"]
                    new_bboxes = transformed["bboxes"]
                    new_labels = transformed["class_labels"]

                    if not new_bboxes:
                        pbar.update(1)
                        continue

                    out_img_file = seg_out_img / f"{img_path.stem}_aug{i}.jpg"
                    out_lbl_file = seg_out_lbl / f"{img_path.stem}_aug{i}.txt"

                    cv2.imwrite(str(out_img_file), new_img)
                    anns = [[cls] + list(box) for cls, box in zip(new_labels, new_bboxes)]
                    self.save_yolo_annotation(out_lbl_file, anns)
                    pbar.update(1)


    # ====================================================
    # Main runner
    # ====================================================
    def run(self, train=True, valid=True, test=True,
            n_copies=[2,2,2], multithread=False,
            visualize_results=True, num_vis_samples=3):

        print(f"Starting dataset augmentation...")
        print(f"Input : {self.input_path}")
        print(f"Output: {self.output_path}")

        tasks = []
        if train: tasks.append(("train", n_copies[0]))
        if valid: tasks.append(("valid", n_copies[1]))
        if test:  tasks.append(("test",  n_copies[2]))

        if multithread and len(tasks) > 1:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                futures = [executor.submit(self.augment_segment, seg, copies)
                           for seg, copies in tasks]
                concurrent.futures.wait(futures)
        else:
            for seg, copies in tasks:
                self.augment_segment(seg, copies)
        print(f"\nAugmentation finished. Output saved to: {self.output_path}")

        data_yaml_src = f"{self.input_path}/data.yaml"
        data_yaml_target = "/content/dataset_aug/"
        shutil.copy(data_yaml_src, data_yaml_target)
        print(f"data.yaml copied to: {data_yaml_target}")

        if visualize_results:
            print("\nVisualizing samples...")
            self.visualize_augmentations(num_samples=num_vis_samples)