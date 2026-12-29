#!/usr/bin/env python3
import os
import glob
import shutil
from re import T
from typing import Optional, Tuple, List
import numpy as np
import h5py

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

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
        n_selected_imfs: int = 5,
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
            n_selected_imfs: The number of selected IMFs.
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
        self.n_selected_imfs = n_selected_imfs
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
        _, all_imf_file, point, label = self.samples[idx]
        
        all_imfs_data = []
        for imf_file in all_imf_file:
            with h5py.File(os.path.join(imf_file), 'r') as data:
                keys = list(data.keys())
                real_part = data[keys[0]][point:point+self.img_size, :].T
                imag_part = data[keys[1]][point:point+self.img_size, :].T

            # Ensure that the data is 2D (height, width)
            if real_part.ndim == 3 and real_part.shape[0] == 1:
                real_part = real_part.squeeze(0)
            if imag_part.ndim == 3 and imag_part.shape[0] == 1:
                imag_part = imag_part.squeeze(0)

            all_imfs_data.append((real_part, imag_part))

        # Stack the real and imaginary parts into a 2-channel tensor (channel, height, width)
        stacked_channels = []
        for real_part, imag_part in all_imfs_data:
            stacked_channels.append(real_part)
            stacked_channels.append(imag_part)
        
        data_tensor = np.stack(stacked_channels, axis=0).astype(np.float32)
        data_tensor = torch.from_numpy(data_tensor)
        
        # is transform
        if self.transform:
            data_tensor = self.transform(data_tensor)

        return data_tensor, torch.tensor(label, dtype=torch.long)

    @property
    def num_classes(self):
        """Returns the number of unique classes in the dataset."""
        return self._num_classes


    # def _get_all_data(
    #     self, 
    #     data_root: str,
    #     exp: List[str],
    #     rpm: str,
    #     inch: List[str],
    #     locat: List[str],
    #     overlap: float = 0.1
    # ) -> Tuple[Tuple[str, str, int, int]]:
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

    def _get_all_data(
        self, 
        data_root: str,
        exp: List[str],
        rpm: str,
        inch: List[str],
        locat: List[str],
        overlap: float = 0.1
    ) -> Tuple[Tuple[str, List[str], int, int]]:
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
                    all_imf_files = []
                    for idx_imf in range(len(glob.glob(fpath + '/Normal-*'))):
                        fname = f"{locat[j]}-{idx_imf+1}.mat"
                        all_imf_files.append(os.path.join(fpath, fname))
                        if idx_imf == self.n_selected_imfs - 1:
                            with h5py.File(os.path.join(fpath, fname), 'r') as data:
                                keys = list(data.keys())
                                w, h = data[keys[0]][()].shape

                            idx_image, num_image = self._split_spectrogram((h, w), overlap)
                            for idx in range(num_image):
                                samples += ((class_name, all_imf_files[:self.n_selected_imfs], idx_image[idx], label), )

                    is_normal = False
                elif locat[j] == 'Normal' and is_normal is False:
                    continue
                else:
                    fpath = os.path.join(data_root, exp[0], rpm)
                    class_name = f"{locat[j]}_{inch[i].replace('0.', '')}"
                    label += 1
                    all_imf_files = []
                    for idx_imf in range(len(glob.glob(fpath + f'/{inch[i]}-{locat[j]}-*'))):
                        fname = f"{inch[i]}-{locat[j]}-{idx_imf+1}.mat"
                        all_imf_files.append(os.path.join(fpath, fname))
                        if idx_imf == self.n_selected_imfs - 1:
                            with h5py.File(os.path.join(fpath, fname), 'r') as data:
                                keys = list(data.keys())
                                w, h = data[keys[0]][()].shape

                            idx_image, num_image = self._split_spectrogram((h, w), overlap)
                            for idx in range(num_image):
                                samples += ((class_name, all_imf_files[:self.n_selected_imfs], idx_image[idx], label), )
        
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

def calculate_dataset_mean_std(dataset: STFTDataset, batch_size: int = 32):
    """
    计算给定数据集每个通道的均值和标准差。
    Args:
        dataset: 您的STFTDataset实例。
        batch_size: 用于DataLoader的批处理大小。
    Returns:
        tuple: (mean_per_channel, std_per_channel)
               mean_per_channel: 一个形状为 (num_channels,) 的Tensor。
               std_per_channel: 一个形状为 (num_channels,) 的Tensor。
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=os.cpu_count() // 2 or 1) # 考虑多进程加载
    
    # 假设第一个样本来确定通道数和图片尺寸
    # 注意：这里我们假设数据集至少有一个样本
    if len(dataset) == 0:
        raise ValueError("Dataset is empty, cannot calculate mean and std.")
        
    sample_data, _ = dataset[0]
    num_channels = sample_data.shape[0] # 获取通道数
    
    sum_per_channel = torch.zeros(num_channels)
    sum_sq_per_channel = torch.zeros(num_channels)
    total_pixels_per_channel = 0
    
    print(f"开始计算数据集的均值和标准差，总样本数: {len(dataset)}")
    
    for i, (data_tensor, _) in enumerate(dataloader):
        # data_tensor 的形状应该是 (batch_size, num_channels, height, width)
        
        # 将每个批次的通道数据展平，并累加
        # (batch_size, num_channels, height, width) -> (num_channels, batch_size * height * width)
        data_tensor_reshaped = data_tensor.permute(1, 0, 2, 3).reshape(num_channels, -1)
        
        sum_per_channel += torch.sum(data_tensor_reshaped, dim=1)
        sum_sq_per_channel += torch.sum(data_tensor_reshaped ** 2, dim=1)
        
        total_pixels_per_channel += data_tensor_reshaped.shape[1]
        
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1}/{len(dataloader)} 个批次...")

    mean_per_channel = sum_per_channel / total_pixels_per_channel
    
    # 方差 = (平方和 / N) - (均值)^2
    variance_per_channel = (sum_sq_per_channel / total_pixels_per_channel) - (mean_per_channel ** 2)
    
    # 确保方差非负（由于浮点数精度问题，可能出现微小负值）
    variance_per_channel[variance_per_channel < 0] = 0 
    
    std_per_channel = torch.sqrt(variance_per_channel)
    
    return mean_per_channel, std_per_channel

# ----------------------------------------------------------------------

# def run_test():
#     data_root = "Datasets/ProcessedCWRU/STFT"
#     img_size = 256
#     overlap = 0.1
#     selected_imfs=15
#     is_full = False
#     is_training = True
#     val_ratio = 0.5
#     seed = 42
    

#     print("\n--- Instantiating STFTDataset ---")
#     dataset = STFTDataset(
#                   data_root=data_root, 
#                   img_size=img_size, 
#                   overlap=overlap, 
#                   n_selected_imfs=selected_imfs,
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
#         assert data.shape[1:] == (selected_imfs*2, img_size, img_size), f"Data shape mismatch! Expected ({selected_imfs*2}, {img_size}, {img_size}), got {data.shape[1:]}"
#         assert labels.dtype == torch.long, f"Labels dtype mismatch! Expected torch.long, got {labels.dtype}"
        
#         if i >= 3: # 只检查前几个 batch
#             break

#     # 计算均值和标准差
#     mean_vals, std_vals = calculate_dataset_mean_std(dataset, batch_size=32)
    
#     print(f"\n计算得到的每个通道的均值: {mean_vals.tolist()}")
#     print(f"计算得到的每个通道的标准差: {std_vals.tolist()}")

#     print("\n--- Test Finished ---")


# if __name__ == "__main__":
#     run_test()