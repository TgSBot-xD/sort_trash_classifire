from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from configuration import configuration, generator_cpu
from model import TrashDataset, get_dict_data
from train_model.train import transforms_image_baseline, transforms_image_train_aug

paths, label = get_dict_data(Path("./data"))
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    paths, label, test_size=0.30, stratify=label, random_state=configuration["seed"]
)
validation_paths, test_paths, validation_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    shuffle=True,
    stratify=temp_labels,
    random_state=configuration["seed"],
)

dataset_train = TrashDataset(train_paths, train_labels, transforms_image_baseline)
dataset_train_aug = TrashDataset(train_paths, train_labels, transforms_image_train_aug)
dataset_validation = TrashDataset(
    validation_paths, validation_labels, transforms_image_baseline
)
dataset_test = TrashDataset(test_paths, test_labels, transforms_image_baseline)

loader_train = DataLoader(dataset_train_aug, 18, shuffle=True, generator=generator_cpu)
loader_val = DataLoader(dataset_validation, 18, shuffle=False, generator=generator_cpu)
loader_test = DataLoader(dataset_test, 18, shuffle=False, generator=generator_cpu)
