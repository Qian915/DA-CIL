import os
import sys
import time
import torch
import argparse
import numpy as np
import pandas as pd
import json
from datetime import datetime
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt


# Import local modules
from lib.data.IncrementalDataLoader import LogsDataLoader
from lib.model.CIL_model import IncrementalLSTMClassifier
from lib.model.model_learning import ModelLearning
from lib.utils.CDD import EMAFeatureExtractor


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="DA-CIL for Next Activity Prediction")
    # Dataset parameters
    parser.add_argument("--dataset", type=str, default="Sepsis", 
                        help="Name of the dataset")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Path to the data directory")
    parser.add_argument("--window_type", type=str, default="month", choices=["day", "week", "month", None],
                        help="Type of time window for test batches")
    parser.add_argument("--train_test_ratio", type=float, default=0.10,
                        help="Ratio for splitting training and test data")
    
    # Model parameters
    parser.add_argument("--embedding_dim", type=int, default=64,
                        help="Dimension of activity embeddings")
    parser.add_argument("--hidden_dim", type=int, default=128,
                        help="Dimension of LSTM hidden state")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Maximum number of epochs for training and updates")
    parser.add_argument("--patience", type=int, default=10,
                        help="Patience for early stopping")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for training and evaluation")
    parser.add_argument("--learning_rate", type=float, default=0.002,
                        help="Learning rate for model training and updates")
    
    # Drift detection parameters
    parser.add_argument("--sliding_window_size", type=int, default=3,
                        help="Size of the sliding window for computing statistics")
    parser.add_argument("--k", type=int, default=3,
                        help="Multiplier for MAD in threshold calculation")
    parser.add_argument("--momentum", type=float, default=0.9,
                        help="Momentum for EMA feature extractor")
        
    # Misc parameters
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device for training/evaluation")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="Directory to save results")
    
    return parser.parse_args()

def create_output_dir(args):
    """Create output directory for results."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if args.window_type:
        output_dir = os.path.join(args.output_dir, args.dataset, args.window_type, f"DA-CIL_{timestamp}")
    else:
        output_dir = os.path.join(args.output_dir, args.dataset, "no_window", f"DA-CIL_{timestamp}")
        
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def save_parameters(args, output_dir):
    """Save all parameter settings to a file."""
    params_dict = vars(args)
    
    with open(os.path.join(output_dir, "parameters.json"), 'w') as f:
        json.dump(params_dict, f, indent=4)
    

def main():
    """Main function for the DA-CIL pipeline."""
    args = parse_arguments()
    output_dir = create_output_dir(args)
    save_parameters(args, output_dir)
    
    print(f"=== DA-CIL for {args.dataset} ===")
    
    # === LOAD DATA ===
    print("\n=== Loading Data ===")
    loader = LogsDataLoader(
        dataset_name=args.dataset,
        dir_path=args.data_dir,
        window_type=args.window_type
    )
    loader.load_data()
    train_df, test_df = loader.split_train_test(args.train_test_ratio)
    
    # === MODEL TRAINING ===
    print("\n=== Training Model ===")
    train_dataloader = loader.encode_and_prepare(train_df, args.batch_size, shuffle=True)
    vocab_size = len(loader.vocab_mapper.token_vocab)
    num_classes = len(loader.vocab_mapper.label_vocab)
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Initialize and train the model
    model = IncrementalLSTMClassifier(
        vocab=loader.vocab_mapper.token_vocab,
        embed_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        padding_idx=loader.vocab_mapper.pad_idx
    ).to(device)
    
    model_learner = ModelLearning(model, lr=args.learning_rate, epochs=args.epochs, patience=args.patience, device=device)
    model_learner.train(train_dataloader)

    # Initialize drift detector and compute statistics for the first window
    detector = EMAFeatureExtractor(model_learner.model.feature_extractor, sliding_window_size=args.sliding_window_size, k=args.k, momentum=args.momentum, device=device)
    _ = detector.compute_current_window_statistics(train_dataloader)

    # === PREDICTION ===
    test_windows = loader.create_batches(test_df)
    
    # Tracking variables
    window_ids = []
    window_predictions = []
    window_ground_truth = []
    window_accuracies = []
    window_unseen_accuracies = []
    window_seen_accuracies = []
    window_shifted_accuracies = []
    window_not_shifted_accuracies = []
    window_unseen_numbers = []
    window_seen_numbers = []
    window_shifted_numbers = []
    window_not_shifted_numbers = []
    window_unseen_activities = []
    window_seen_activities = []
    window_shifted_activities = []
    window_not_shifted_activities = []
    window_unseen_ratios = []
    window_update_times = []
    window_drift_max = []
    window_drift_median = []
    window_drift_mean = []
    total_update_time = 0
    total_update_steps = 0

    # Process each window
    for i, (window_time, window_df) in enumerate(test_windows.items()):
        print(f"\n=== Predicting window {i+1}/{len(test_windows)} until {window_time} ===")        
        window_dataloader = loader.encode_and_prepare(window_df, args.batch_size, shuffle=False)
        
        # Check for unseen activities and expand model accordingly
        vocab_expanded = False
        if len(loader.vocab_mapper.token_vocab) > len(model_learner.model.feature_extractor.embed.vocab):
            tokens_to_add = [t for t in loader.vocab_mapper.token_vocab.keys() 
                            if t not in model_learner.model.feature_extractor.embed.vocab]
            if tokens_to_add:
                model_learner.model.feature_extractor.embed.expand_vocab(tokens_to_add)
                vocab_expanded = True
            
        if len(loader.vocab_mapper.label_vocab) > model_learner.model.classifier.out_features:
            model_learner.model.incremental_learning([], len(loader.vocab_mapper.label_vocab))        
        
        # Update teacher extractor if vocabulary expanded (before drift detection)
        if vocab_expanded:
            detector.update_teacher(model_learner.model.feature_extractor)
        
        # Make predictions
        accuracy, predictions, ground_truth = model_learner.predict(window_dataloader)
        
        # Store results
        window_ids.append(i)
        window_predictions.append(predictions)
        window_ground_truth.append(ground_truth)
        window_accuracies.append(round(accuracy*100, 2))
        print(f"Window accuracy: {accuracy*100:.2f}")
        
        # === DRIFT DETECTION ===
        print("-> Drift Detection <-")
        unseen_activities, shifted_activities, not_shifted_activities = detector.detect_drifts(window_dataloader)     
        seen_activities = shifted_activities | not_shifted_activities   # seen activities are the shifted and not shifted activities
        total_activities = unseen_activities | seen_activities    # all unique activities in the current window
        window_unseen_ratios.append(round(len(unseen_activities) / len(total_activities), 2))
        # capture current window drift score (max/median/mean over activities)
        current_drift_scores = detector.window_drift_scores.get(detector.window_id, {})
        if len(current_drift_scores) > 0:
            current_window_drift = max(current_drift_scores.values())
            scores_list = list(current_drift_scores.values())
            scores_list_sorted = sorted(scores_list)
            n_scores = len(scores_list_sorted)
            if n_scores % 2 == 1:
                median_window_drift = scores_list_sorted[n_scores // 2]
            else:
                median_window_drift = 0.5 * (scores_list_sorted[n_scores // 2 - 1] + scores_list_sorted[n_scores // 2])
            mean_window_drift = sum(scores_list) / len(scores_list)
            window_drift_max.append(round(current_window_drift, 2))
            window_drift_median.append(round(median_window_drift, 2))
            window_drift_mean.append(round(mean_window_drift, 2))
        else:
            current_window_drift = 0.0
            window_drift_max.append(0.0)
            window_drift_median.append(0.0)
            window_drift_mean.append(0.0)
        # store window-specific metrics for all activities: numbers and accuracies (unseen, seen,shifted, not shifted)
        window_unseen_activities.append(list(unseen_activities) if len(unseen_activities) > 0 else [])
        if len(unseen_activities) > 0:
            window_unseen_numbers.append(len(unseen_activities))
            unseen_mask = torch.isin(ground_truth, torch.tensor(list(unseen_activities), dtype=ground_truth.dtype))
            unseen_indices = unseen_mask.nonzero(as_tuple=True)[0]
            if len(unseen_indices) > 0:
                window_unseen_accuracies.append(round(accuracy_score(ground_truth[unseen_indices], predictions[unseen_indices])*100, 2))
            else:
                window_unseen_accuracies.append(0)
        else:
            window_unseen_numbers.append(0)
            window_unseen_accuracies.append(0)

        window_seen_activities.append(list(seen_activities) if len(seen_activities) > 0 else [])
        if len(seen_activities) > 0:
            window_seen_numbers.append(len(seen_activities))
            seen_mask = torch.isin(ground_truth, torch.tensor(list(seen_activities), dtype=ground_truth.dtype))
            seen_indices = seen_mask.nonzero(as_tuple=True)[0]
            if len(seen_indices) > 0:
                window_seen_accuracies.append(round(accuracy_score(ground_truth[seen_indices], predictions[seen_indices])*100, 2))
            else:
                window_seen_accuracies.append(0)
        else:
            window_seen_numbers.append(0)
            window_seen_accuracies.append(0)
        
        window_shifted_activities.append(list(shifted_activities) if len(shifted_activities) > 0 else [])
        if len(shifted_activities) > 0:
            window_shifted_numbers.append(len(shifted_activities))
            shifted_mask = torch.isin(ground_truth, torch.tensor(list(shifted_activities), dtype=ground_truth.dtype))
            shifted_indices = shifted_mask.nonzero(as_tuple=True)[0]
            if len(shifted_indices) > 0:
            window_shifted_accuracies.append(round(accuracy_score(ground_truth[shifted_indices], predictions[shifted_indices])*100, 2))
            else:
                window_shifted_accuracies.append(0)
        else:
            window_shifted_numbers.append(0)
            window_shifted_accuracies.append(0)

        window_not_shifted_activities.append(list(not_shifted_activities) if len(not_shifted_activities) > 0 else [])
        if len(not_shifted_activities) > 0:
            window_not_shifted_numbers.append(len(not_shifted_activities))
            not_shifted_mask = torch.isin(ground_truth, torch.tensor(list(not_shifted_activities), dtype=ground_truth.dtype))
            not_shifted_indices = not_shifted_mask.nonzero(as_tuple=True)[0]
            if len(not_shifted_indices) > 0:
                window_not_shifted_accuracies.append(round(accuracy_score(ground_truth[not_shifted_indices], predictions[not_shifted_indices])*100, 2))
            else:
                window_not_shifted_accuracies.append(0)
        else:
            window_not_shifted_numbers.append(0)
            window_not_shifted_accuracies.append(0)


        # === Data Augmentation and Model Update ===
        update_start_time = time.time()
        drift_noise_floor = 0.15
        if len(unseen_activities) > 0 or current_window_drift > drift_noise_floor:
            model_learner.update_da_kd(
                window_dataloader,
                unseen_activities,
                shifted_activities,
                not_shifted_activities,
                detector
            )
            if len(window_dataloader.dataset) >= 2:
            total_update_steps += 1

        update_time = time.time() - update_start_time
        window_update_times.append(update_time)
        total_update_time += update_time

        # === Update Drift Detector after model update ===
        detector.update_teacher(model_learner.model.feature_extractor)
    
    # === PERFORMANCE EVALUATION ===
    print("\n=== Performance Evaluation ===")
    
    # 1. Save per-window predictions/ground_truth and shifted/unseen activities
    predictions_path = os.path.join(output_dir, "window_predictions.json")
    predictions_payload = []
    for wid, preds, gts, unse, see, shft, not_shft in zip(
        window_ids,
        window_predictions,
        window_ground_truth,
        window_unseen_activities,
        window_seen_activities,
        window_shifted_activities,
        window_not_shifted_activities,
    ):
        predictions_payload.append({
            "window_id": wid,
            "predictions": preds.cpu().tolist(),
            "ground_truth": gts.cpu().tolist(),
            "unseen_activities": unse,
            "seen_activities": see,
            "shifted_activities": shft,
            "not_shifted_activities": not_shft,
        })
    with open(predictions_path, "w") as f:
        json.dump(predictions_payload, f, indent=2)

    # 2. Save overall results: accuracy (overall, drifted, seen) and update time
    all_predictions = torch.cat([pred.cpu() for pred in window_predictions])
    all_ground_truth = torch.cat([gt.cpu() for gt in window_ground_truth])
    all_predictions = all_predictions.cpu().numpy()
    all_ground_truth = all_ground_truth.cpu().numpy()

    # calculate the average unseen, seen, shifted and not shifted accuracies across all windows
    unseen_accuracy = sum(window_unseen_accuracies) / len(window_unseen_accuracies)
    seen_accuracy = sum(window_seen_accuracies) / len(window_seen_accuracies)
    shifted_accuracy = sum(window_shifted_accuracies) / len(window_shifted_accuracies)
    not_shifted_accuracy = sum(window_not_shifted_accuracies) / len(window_not_shifted_accuracies)
    
    overall_results = {
        "accuracy": f"{accuracy_score(all_ground_truth, all_predictions)*100:.2f}",
        "unseen_accuracy": f"{unseen_accuracy:.2f}",
        "seen_accuracy": f"{seen_accuracy:.2f}",
        "shifted_accuracy": f"{shifted_accuracy:.2f}",
        "not_shifted_accuracy": f"{not_shifted_accuracy:.2f}",
        "total_update_time": f"{total_update_time:.2f}",
        "total_update_steps": total_update_steps,
        "total_windows": len(test_windows),
    }
    print(f"Overall accuracy: {overall_results['accuracy']}")
    print(f"Unseen accuracy: {overall_results['unseen_accuracy']}")
    print(f"Seen accuracy: {overall_results['seen_accuracy']}")
    print(f"Shifted accuracy: {overall_results['shifted_accuracy']}")
    print(f"Not shifted accuracy: {overall_results['not_shifted_accuracy']}")
    print(f"Total update time: {overall_results['total_update_time']}")
    print(f"Updated/total steps: {overall_results['total_update_steps']}/{overall_results['total_windows']}")
    
    overall_results_path = os.path.join(output_dir, "overall_results.json")
    with open(overall_results_path, "w") as f:
        json.dump(overall_results, f, indent=2)
    
    # 3. Save window-specific results: accuracy, drift score (max per window), and update time
    window_results = pd.DataFrame({
        "window_ids": window_ids,
        "overall_accuracy": window_accuracies,
        "unseen_number": window_unseen_numbers,
        "unseen_ratio": window_unseen_ratios,
        "unseen_accuracy": window_unseen_accuracies,
        "seen_number": window_seen_numbers,
        "seen_accuracy": window_seen_accuracies,
        "shifted_number": window_shifted_numbers,
        "shifted_accuracy": window_shifted_accuracies,
        "not_shifted_number": window_not_shifted_numbers,
        "not_shifted_accuracy": window_not_shifted_accuracies,
        "drift_score_max": window_drift_max,
        "drift_score_median": window_drift_median,
        "drift_score_mean": window_drift_mean,
        "update_time": window_update_times
    })
    window_results_csv = os.path.join(output_dir, "window_results.csv")
    window_results.to_csv(window_results_csv, index=False)


    print(f"\nResults saved to {output_dir}")
    print("\nDone!")
    

if __name__ == "__main__":
    main() 