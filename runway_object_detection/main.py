import fiftyone.zoo as foz

dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="validation",
    label_types=["detections"],
    classes=["bird", "truck", "car", "bottle", "backpack", "suitcase"],
    max_samples=100,
)

print(dataset)