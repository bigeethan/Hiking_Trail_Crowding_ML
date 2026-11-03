import torch
import torch.nn as nn
from tqdm.auto import tqdm
from model import load_model
from process_data import load_training_data

NUM_CLASSES = 4
IGNORE_INDEX = 255
NUM_OF_EPOCHS = 10
CLASS_NAMES = [
    "Vegetation",
    "Trail",
    "Obstacle",
    "Sky"
]

def validate_model(model, validation_data, loss_def, device):
    '''
    Evaluate the model on the validation data
    '''
    model.eval()

    running_loss = 0.0
    correct_pixels = 0
    total_pixels = 0

    confusion_matrix = torch.zeros(
        NUM_CLASSES, NUM_CLASSES, dtype=torch.int64
    )

    with torch.no_grad():
        for images, masks in validation_data:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs["out"], dim=1)

            loss = loss_def(outputs["out"], masks)
            running_loss += loss.item()

            valid_pixels = masks != IGNORE_INDEX

            correct_pixels += (
                (predictions == masks) & valid_pixels
            ).sum().item()

            total_pixels += valid_pixels.sum().item()

            actual = masks[valid_pixels]
            predicted = predictions[valid_pixels]

            indices = actual * NUM_CLASSES + predicted

            confusion_matrix += torch.bincount(
                indices,
                minlength=NUM_CLASSES ** 2
            ).reshape(NUM_CLASSES, NUM_CLASSES).cpu()

    val_loss = running_loss / len(validation_data)
    pixel_accuracy = correct_pixels / total_pixels

    true_positives = torch.diag(confusion_matrix)

    actual_counts = confusion_matrix.sum(dim=1)
    predicted_counts = confusion_matrix.sum(dim=0)

    union = actual_counts + predicted_counts - true_positives

    class_ious = torch.full((NUM_CLASSES,), float("nan"))

    present_classes = union > 0
    class_ious[present_classes] = (
        true_positives[present_classes].float()
        / union[present_classes].float()
    )

    mean_iou = torch.nanmean(class_ious).item()

    return val_loss, pixel_accuracy, class_ious, mean_iou

def train_model():
    '''
    Train the model on the data, evaluate it, and save it if it's the best one
    '''
    device = torch.device(
      "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = load_model().to(device)
    training_data, freiburg_validation_data = load_training_data()

    loss_def = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.backbone.layer4.parameters(),
                "lr": 1e-5
            },
            {
                "params": model.classifier.parameters(),
                "lr": 1e-4
            },
            {
                "params": model.aux_classifier.parameters(),
                "lr": 1e-4
            }
        ],
        weight_decay=1e-4
    )

    for epoch in range(NUM_OF_EPOCHS):
        model.train()
        running_loss = 0.0
        correct_pixels = 0
        total_pixels = 0

        for images, masks in tqdm(training_data, desc=f"Epoch {epoch + 1}/{NUM_OF_EPOCHS}"):
            images = images.to(device)
            masks = masks.to(device)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Main segmentation loss
            main_loss = loss_def(
                outputs["out"],
                masks
            )

            # Auxiliary loss
            if "aux" in outputs:
                aux_loss = loss_def(
                    outputs["aux"],
                    masks
                )

                loss = main_loss + 0.4 * aux_loss
            else:
                loss = main_loss

            # Backpropagation
            loss.backward()

            # Update model parameters
            optimizer.step()

            running_loss += loss.item()
            predictions = torch.argmax(outputs["out"], dim=1)
            valid_pixels = masks != 255
            correct_pixels += (
                (predictions == masks) & valid_pixels
            ).sum().item()
            total_pixels += valid_pixels.sum().item()

        current_epoch_loss = running_loss / len(training_data)
        current_epoch_accuracy = correct_pixels / total_pixels

        print(f"Training Accuracy: {current_epoch_accuracy * 100:.2f}%")
        print(f"Training Loss: {current_epoch_loss:.4f}")

        # Validation
        val_loss, val_accuracy, class_ious, val_miou = validate_model(
            model,
            freiburg_validation_data,
            loss_def,
            device
        )

        print(f"\nValidation Loss: {val_loss:.4f}")
        print(f"Validation Pixel Accuracy: {val_accuracy * 100:.2f}%")
        print(f"Validation Mean IoU: {val_miou:.4f}")

        print("\nPer-Class IoU:")

        for class_name, iou in zip(CLASS_NAMES, class_ious):
            if torch.isnan(iou):
                print(f"{class_name}: N/A")
            else:
                print(f"{class_name}: {iou.item():.4f}")

        if val_miou > best_miou or epoch == 0:
            print(f"Saving model...")

            best_miou = val_miou
            torch.save(model.state_dict(), "best_model.pth")

if __name__ == "__main__":
    train_model()
