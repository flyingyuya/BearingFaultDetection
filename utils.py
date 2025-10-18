#!/usr/bin/env python3
import os
import glob
from re import T
from typing import Optional,Tuple, List
import numpy as np
import h5py

import torch
from torch.utils.data import Dataset

from sklearn.model_selection import train_test_split

class STFTDataset(Dataset):
    def __init__(self,
        data_root: Optional[str],
        exp: Tuple[str] = ('12DriveEndFault','NormalBaseline'),
        rpm: str= '1797',
        inch: Tuple[str] = ('0.007','0.014','0.021'),
        locat: Tuple[str] = ('Normal','Ball','InnerRace','OuterRace6'),
        img_size: int = 256,
        overlap: float = 0.1,
        is_full: bool = False,
        is_training: bool = True,
        val_ratio: float = 0.2,
        dataset_seed: int = 42,
        transform = None
    ):
        """ 
            Initialize the STFTDataset.
        Args:
            data_root: The root directory of the data.
            exp: The experiment name. exp[0] is the fault type, exp[1] is the normal type.
            rpm: The rpm.
            inch: The inch.
            locat: The location.
            img_size: The size of the image.
            overlap: The overlap ratio.
            is_full: Whether to use the full dataset for training.
            is_training: Whether to use the training set.
                NOTE: If `is_full` is used, `is_training` will become invalid.
            val_ratio: The ratio of the validation set.
            dataset_seed: The random seed for the dataset.
            transform: The transform to apply to the data.
        """
        self.data_root = data_root
        self.exp = exp
        self.rpm = rpm
        self.inch = inch
        self.locat = locat
        self.img_size = img_size
        self.overlap = overlap
        self.is_full = is_full
        self.is_training = is_training
        self.val_ratio = val_ratio
        self.dataset_seed = dataset_seed
        self.transform = transform

        """ NOTE: It is a tuple of tuples, each containing the class name, the file path, 
        the starting point of the spectrogram, and the label. """
        all_raw_samples = self._get_all_data(
                            self.data_root,
                            self.exp,
                            self.rpm,
                            self.inch,
                            self.locat,
                            self.overlap
                        )
        
        # Calculate the total number of categories
        labels_total = set()
        for _, _, _, label in all_raw_samples:
            labels_total.add(label)
        self._num_classes = max(labels_total) + 1 if labels_total else 1

        if self.is_full:
            self.samples = all_raw_samples
        else:
            train_samples, val_samples = train_test_split(
                all_raw_samples,
                test_size=self.val_ratio,
                random_state=self.dataset_seed,
                stratify=[s[3] for s in all_raw_samples] if all_raw_samples else None
            )

            if self.is_training:
                self.samples = train_samples
            else:
                self.samples = val_samples
            
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        _, filepath, point, label = self.samples[idx]
        
        with h5py.File(os.path.join(filepath), 'r') as data:
            keys = list(data.keys())
            real_part = data[keys[0]][point:point+self.img_size, :].T
            imag_part = data[keys[1]][point:point+self.img_size, :].T

        # Ensure that the data is 2D (height, width)
        if real_part.ndim == 3 and real_part.shape[0] == 1:
            real_part = real_part.squeeze(0)
        if imag_part.ndim == 3 and imag_part.shape[0] == 1:
            imag_part = imag_part.squeeze(0)

        # Stack the real and imaginary parts into a 2-channel tensor (channel, height, width)
        data_tensor = np.stack([real_part, imag_part], axis=0).astype(np.float32)
        data_tensor = torch.from_numpy(data_tensor)
        
        # is transform
        if self.transform:
            data_tensor = self.transform(data_tensor)

        return data_tensor, torch.tensor(label, dtype=torch.long)

    @property
    def num_classes(self):
        """Returns the number of unique classes in the dataset."""
        return self._num_classes


    def _get_all_data(
        self, 
        data_root: str,
        exp: List[str],
        rpm: str,
        inch: List[str],
        locat: List[str],
        overlap: float = 0.1
    ) -> Tuple[Tuple[str, str, int, int]]:
        """ 
            Get all data information from the data root.
        Args:
            data_root: The root directory of the data.
            exp: The experiment name. exp[0] is the fault type, exp[1] is the normal type.
            rpm: The rpm.
            inch: The inch.
            locat: The location.
            overlap: The overlap ratio.

        Returns:
            A tuple of tuples, each containing the class name, the file path, 
            the starting point of the spectrogram, and the label.
        """
        is_normal = True
        samples = ()
        for i in range(len(inch)):
            for j in range(len(locat)):
                if locat[j] == 'Normal' and is_normal is True:
                    fpath = os.path.join(data_root, exp[1], rpm)
                    class_name = "Normal"
                    label = 0
                    for idx_imf in range(len(glob.glob(fpath + '/Normal-*'))):
                        fname = f"{locat[j]}-{idx_imf+1}.mat"
                        with h5py.File(os.path.join(fpath, fname), 'r') as data:
                            keys = list(data.keys())
                            w, h = data[keys[0]][()].shape

                        idx_image, num_image = self._split_spectrogram((h, w), overlap)
                        for idx in range(num_image):
                            samples += ((class_name, os.path.join(fpath, fname), idx_image[idx], label), )

                        is_normal = False
                elif locat[j] == 'Normal' and is_normal is False:
                    continue
                else:
                    fpath = os.path.join(data_root, exp[0], rpm)
                    class_name = f"{locat[j]}_{inch[i].replace('0.', '')}"
                    label += 1
                    for idx_imf in range(len(glob.glob(fpath + f'/{inch[i]}-{locat[j]}-*'))):
                        fname = f"{inch[i]}-{locat[j]}-{idx_imf+1}.mat"
                        with h5py.File(os.path.join(fpath, fname), 'r') as data:
                            keys = list(data.keys())
                            w, h = data[keys[0]][()].shape

                        idx_image, num_image = self._split_spectrogram((h, w), overlap)
                        for idx in range(num_image):
                            samples += ((class_name, os.path.join(fpath, fname), idx_image[idx], label), )
        
        return samples

    def _split_spectrogram(
        self,
        size: Tuple[int, int],
        overlap: float = 0.1
    ) -> Tuple[List[int], int]:
        """ 
            Split an STFT time-frequency image matrix to meet the standard image size.
        Args:
            size: The size of the input time-frequency image matrix.
                NOTE: It is necessary to ensure that the width of the image 
                is greater than or equal to its height, otherwise it cannot be segmented.
            overlap: The overlap ratio between each image.
        
        Returns:
            List of starting point coordinates for the corresponding segmented images 
            and the number of segmented images.
        """
        h, w = size
        if h != self.img_size:
            raise ValueError(
                "The height of STFT data does not match the specified image size (self.img_size)."
            )

        if w <= h:
            return ([0], 1)

        step = int(h * (1 - overlap))
        if step == 0:
            step = 1

        idx_image = []

        # Calculate the starting point from left to right, 
        # ensuring coverage of the entire width
        current_start_idx = 0
        while True:
            idx_image.append(current_start_idx)
            next_start_idx = current_start_idx + step

            # Ensure that the width of the last segment is still h.
            if next_start_idx + h > w:
                last_start_idx = w - h
                if last_start_idx not in idx_image:
                    idx_image.append(last_start_idx)
                break
            
            current_start_idx = next_start_idx

        idx_image = sorted(list(set(idx_image)))
        num_image = len(idx_image)

        return (idx_image, num_image)


# # ----------------------------------------------------------------------
# import shutil
# from torch.utils.data import DataLoader

# def create_dummy_h5_file(filepath, real_shape, imag_shape):
#     """创建模拟的HDF5文件，包含'real'和'imag'数据集"""
#     os.makedirs(os.path.dirname(filepath), exist_ok=True)
#     with h5py.File(filepath, 'w') as f:
#         f.create_dataset('real', data=np.random.rand(*real_shape).astype(np.float32))
#         f.create_dataset('imag', data=np.random.rand(*imag_shape).astype(np.float32))
#     print(f"Created dummy file: {filepath} with shapes {real_shape}, {imag_shape}")

# def run_test():
#     test_data_root = "./test_data_for_stft_dataset"
#     img_size = 256
#     overlap = 0.1
#     is_full = False
#     is_training = True
#     val_ratio = 0.2
#     seed = 42
    
#     # 清理旧的测试数据
#     if os.path.exists(test_data_root):
#         shutil.rmtree(test_data_root)
#         print(f"Cleaned up existing test data at {test_data_root}")

#     # 模拟数据文件结构和内容
#     # 假设 spectrogram 原始尺寸是 (宽度, 高度)，例如 (467, 256)
#     original_width = 467 
#     original_height = img_size # 模拟文件高度与目标img_size一致

#     # 模拟 NormalBaseline
#     normal_base_path = os.path.join(test_data_root, 'NormalBaseline', '1797')
#     create_dummy_h5_file(os.path.join(normal_base_path, 'Normal-1.mat'), (original_width, original_height), (original_width, original_height))
#     create_dummy_h5_file(os.path.join(normal_base_path, 'Normal-2.mat'), (original_width, original_height), (original_width, original_height))

#     # 模拟 12DriveEndFault
#     fault_base_path = os.path.join(test_data_root, '12DriveEndFault', '1797')
#     for inch_val in ['0.007', '0.014', '0.021']:
#         for loc in ['Ball', 'InnerRace', 'OuterRace6']:
#             create_dummy_h5_file(os.path.join(fault_base_path, f"{inch_val}-{loc}-1.mat"), (original_width, original_height), (original_width, original_height))
#             create_dummy_h5_file(os.path.join(fault_base_path, f"{inch_val}-{loc}-2.mat"), (original_width, original_height), (original_width, original_height))
#             create_dummy_h5_file(os.path.join(fault_base_path, f"{inch_val}-{loc}-3.mat"), (original_width, original_height), (original_width, original_height))


#     print("\n--- Instantiating STFTDataset ---")
#     dataset = STFTDataset(
#                   data_root=test_data_root, 
#                   img_size=img_size, 
#                   overlap=overlap, 
#                   is_full=is_full,
#                   is_training=is_training,
#                   val_ratio=val_ratio, 
#                   dataset_seed=seed,
#               )

#     print(f"\nTotal samples loaded: {len(dataset)}")
    
#     print("\n--- Verifying samples (first 10 entries) ---")
#     for i in range(min(10, len(dataset.samples))):
#         print(f"Sample {i}: {dataset.samples[i]}")

#     print("\n--- Iterating through DataLoader to verify __getitem__ ---")
#     # 使用 DataLoader 验证 __getitem__
#     # 注意：如果您的 transform 导致 batch 尺寸变化，可能需要自定义 collate_fn
#     # 这里我们使用一个简单的 DataLoader
#     dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

#     for i, (data, labels) in enumerate(dataloader):
#         print(f"Batch {i+1}:")
#         print(f"  Data batch shape: {data.shape}")
#         print(f"  Labels batch shape: {labels.shape}")
#         print(f"  Data dtype: {data.dtype}")
#         print(f"  Labels dtype: {labels.dtype}")
        
#         # 验证数据形状和标签类型
#         assert data.shape[1:] == (2, img_size, img_size), f"Data shape mismatch! Expected (2, {img_size}, {img_size}), got {data.shape[1:]}"
#         assert labels.dtype == torch.long, f"Labels dtype mismatch! Expected torch.long, got {labels.dtype}"
        
#         if i >= 2: # 只检查前几个 batch
#             break

#     print("\n--- Test Finished ---")
    
#     # 清理测试数据
#     shutil.rmtree(test_data_root)
#     print(f"\nCleaned up test data at {test_data_root}")


# if __name__ == "__main__":
#     run_test()