import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from lib.utils.DA import distribution_aug

class ModelLearning:
    def __init__(self, model, lr=0.002, epochs=100, patience=10, device=None):
        self.model = model
        self.lr = lr
        self.epochs = epochs
        self.patience = patience
        self.device = device
        self.loss_fn = nn.CrossEntropyLoss()

    def train(self, dataloader):
        dataset = dataloader.dataset
        
        if len(dataset) < 2:
            print(f"Warning: Dataset too small ({len(dataset)} samples) for training.")
            return
        
        # For small datasets, use all data for training without validation
        if len(dataset) < 50:
            train_dataset = dataset
            val_dataset = None
            train_loader = DataLoader(train_dataset, batch_size=dataloader.batch_size, shuffle=True)
            val_loader = None
        else:
            train_size = int(len(dataset) * 0.8)
            val_size = len(dataset) - train_size
            if train_size == 0:
                train_size = 1
                val_size = len(dataset) - 1
            train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
            train_loader = DataLoader(train_dataset, batch_size=dataloader.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=dataloader.batch_size, shuffle=False)

        best_val_loss = float('inf')
        patience_counter = 0

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        for epoch in range(self.epochs):
            self.model.train()
            for inputs, labels, _ in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                logits = self.model(inputs)
                loss = self.loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
            scheduler.step()
            # validation
            if val_loader is not None:
                val_loss, val_acc = self._evaluate(val_loader)
                # early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch+1}, Val Acc: {val_acc:.4f}")
                    break
            else:
                small_dataset_epochs = max(3, min(5, len(train_dataset) // 10))
                if epoch == small_dataset_epochs - 1:
                    print(f"Model trained for {small_dataset_epochs} epochs (no validation set, dataset size: {len(train_dataset)})")
                    break

    # Update the model with DA loss for drifted activities and KD loss for not drifted activities
    def update_da_kd(self, dataloader, unseen_activities, shifted_activities, not_shifted_activities, detector):
        '''
        Args:
            dataloader: DataLoader for the current window
            unseen_activities: Set of unseen activities
            shifted_activities: Set of shifted activities
            not_shifted_activities: Set of not shifted activities
            detector: Drift detector
        Returns:
            None
        '''
        # split dataloader into train_loader and val_loader
        dataset = dataloader.dataset
        
        if len(dataset) < 2:
            print(f"Warning: Dataset too small ({len(dataset)} samples). Skipping model update.")
            return
        
        # For small datasets, use all data for training without validation
        if len(dataset) < 50:
            train_dataset = dataset
            val_dataset = None
            train_loader = DataLoader(train_dataset, batch_size=dataloader.batch_size, shuffle=True)
            val_loader = None
        else:
            train_size = int(len(dataset) * 0.8)
            val_size = len(dataset) - train_size
            if train_size == 0:
                train_size = 1
                val_size = len(dataset) - 1
            train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
            train_loader = DataLoader(train_dataset, batch_size=dataloader.batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=dataloader.batch_size, shuffle=False)

        best_val_loss = float('inf')
        patience_counter = 0

        total_augmented_samples = 0
        # DA for drifted activities with distribution augmentation
        if len(unseen_activities) > 0 or len(shifted_activities) > 0:
            print(f"-> Data Augmentation for Unseen and Shifted Activities <-")
            activities_to_augment = unseen_activities | shifted_activities    # combine unseen and shifted activities into a set
            input_features = []
            input_labels = []
            with torch.no_grad():
                for inputs, labels, _ in train_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    input_feats = self.model.extract_features(inputs).to(self.device).detach()
                    if input_feats is not None:
                        input_features.append(input_feats)
                        input_labels.append(labels)
            input_features = torch.cat(input_features, dim=0)
            input_labels = torch.cat(input_labels, dim=0)
            aug_features, aug_labels = distribution_aug(input_features, input_labels, activities_to_augment, gamma=0.3, eps=1e-3, aug_ratio=0.5)
            if aug_features is not None and aug_labels is not None:
                total_augmented_samples = len(aug_features)
                aug_dataset = torch.utils.data.TensorDataset(aug_features, aug_labels)
                aug_loader = DataLoader(aug_dataset, batch_size=dataloader.batch_size, shuffle=True)
                aug_iter = iter(aug_loader)
            else:
                aug_loader = None
                aug_iter = None
        else:
            aug_loader = None
            aug_iter = None

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

        # Adaptive loss weights based on activity distribution
        total_activities = len(shifted_activities) + len(not_shifted_activities) + len(unseen_activities)
        not_shifted_ratio = len(not_shifted_activities) / total_activities
        shifted_ratio = (len(shifted_activities) + len(unseen_activities)) / total_activities

        
        aug_weight = 0.1 + 0.2 * shifted_ratio  # Range: 0.1-0.3, higher when more shifted activities
        kd_weight = 0.1 + 0.2 * not_shifted_ratio  # Range: 0.1-0.3, higher when more not-shifted activities
        
        # Temperature for KD (softens teacher features)
        kd_temperature = 2.0

        not_shifted_ids_tensor = torch.tensor(list(not_shifted_activities), device=self.device)
        for epoch in range(self.epochs):
            self.model.train()
            if aug_loader is not None:
                aug_iter = iter(aug_loader) # reset iterator for each epoch
            
            for inputs, labels, _ in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                # 1) Classification loss for real data
                logits = self.model(inputs)
                loss = self.loss_fn(logits, labels)

                # 2) Augmentation loss for augmented data: fine-tune classifier
                if aug_iter is not None and aug_loader is not None:
                    try:
                        aug_inputs, aug_labels = next(aug_iter)
                    except StopIteration:
                        aug_iter = iter(aug_loader)
                        aug_inputs, aug_labels = next(aug_iter)
                    aug_inputs, aug_labels = aug_inputs.to(self.device), aug_labels.to(self.device)
                    aug_logits = self.model.classifier(aug_inputs)
                    aug_loss = self.loss_fn(aug_logits, aug_labels)
                else:
                    aug_loss = torch.tensor(0.0).to(self.device)

                # 3) KD loss for not-drifted activities: feature-level knowledge distillation
                not_shifted_mask = torch.isin(labels, not_shifted_ids_tensor)
                not_shifted_indices = not_shifted_mask.nonzero(as_tuple=True)[0]
                if len(not_shifted_indices) > 0:
                    inputs_not_shifted = inputs[not_shifted_indices]
                    with torch.no_grad():
                        features_teacher = detector.extract_features(inputs_not_shifted)
                    features_student = self.model.extract_features(inputs_not_shifted)
                    features_teacher_norm = F.normalize(features_teacher / kd_temperature, p=2, dim=1)
                    features_student_norm = F.normalize(features_student / kd_temperature, p=2, dim=1)
                    # Cosine distance = 1 - cosine similarity
                    cosine_sim = F.cosine_similarity(features_student_norm, features_teacher_norm, dim=1).mean()
                    kd_loss = 1.0 - cosine_sim
                else:
                    kd_loss = torch.tensor(0.0).to(self.device)  
                # combine losses
                loss = loss + aug_weight * aug_loss + kd_weight * kd_loss
                loss.backward()
                optimizer.step()
            
            # validation
            if val_loader is not None:
                val_loss, val_acc = self._evaluate(val_loader)
                # early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"-> Model Update <-")
                    print(f"Early stopping at epoch {epoch+1}, Val Acc: {val_acc:.4f}")
                    break
            else:
                small_dataset_epochs = max(3, min(5, len(train_dataset) // 10))
                if epoch == small_dataset_epochs - 1:
                    print(f"-> Model Update <-")
                    print(f"Model updated for {small_dataset_epochs} epochs (no validation set, dataset size: {len(train_dataset)})")
                    break

    def _evaluate(self, val_loader):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels, _ in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                batch_loss = self.loss_fn(outputs, labels)
                total_loss += batch_loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total if total > 0 else 0
        return avg_loss, accuracy

    def predict(self, test_loader):
        self.model.eval()
        predictions = []
        ground_truth = []
        with torch.no_grad():
            for inputs, labels, _ in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs, 1)
                predictions.append(predicted.cpu())
                ground_truth.append(labels.cpu())

        # Concatenate all batches
        predictions = torch.cat(predictions) if predictions else torch.tensor([])
        ground_truth = torch.cat(ground_truth) if ground_truth else torch.tensor([])

        if len(predictions) == 0:
            accuracy = 0.0
        else:
            accuracy = (predictions == ground_truth).float().mean().item()

        return accuracy, predictions, ground_truth