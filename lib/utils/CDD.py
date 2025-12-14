"""
Concept Drift Detection using EMA Feature Extractor (Teacher-Student Architecture).

This module implements drift detection by:
1. Using EMA feature extractor (teacher) for consistent feature space
2. Computing drift scores per activity by comparing current vs previous window using cosine distance
3. Calculating drift thresholds using a sliding window with median and MAD
4. Detecting shifted activities when score > threshold and unseen activities when they haven't been observed before
"""

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from copy import deepcopy
from collections import defaultdict
import sys


class EMAFeatureExtractor:
    """
    EMA Feature Extractor for drift detection using teacher-student architecture.
    
    Student: Current model's feature extractor (embed + LSTM)
    Teacher: EMA version of student, used for drift detection
    """
    
    def __init__(self, student_extractor, sliding_window_size=3, k=3, momentum=0.9, device=None):
        """
        Initialize EMA Feature Extractor.
        
        Args:
            student_extractor: feature extractor (embed + LSTM) from IncrementalLSTMClassifier model, used for teacher extractor creation/update
            sliding_window_size: Size of the sliding window (default: 3)
            k: Multiplier for MAD in threshold calculation (default: 3)
            momentum: EMA momentum coefficient (default: 0.9)
            device: Device to use
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.momentum = momentum
        self.student_extractor = student_extractor
        self.sliding_window_size = sliding_window_size
        self.k = k
        self.window_statistics = {} # {window_id: {activity_idx: {'prototype': tensor, 'median': float, 'mad': float}}}
        self.activity_statistics = {} # {activity_idx: {window_id: prototype}} # keep activitiy statistics (prototype) for each window
        self.window_drift_scores = {} # {window_id: {activity_idx: {drift_score}}}
        self.window_id = 0
        self.observed_activities = set() # set of observed activity labels till the current window

        # Initialize the teacher extractor
        self.teacher_extractor = self._create_teacher_extractor()

    def _create_teacher_extractor(self):
        """Create teacher extractor as a copy of student extractor."""
        self.student_extractor.to(self.device)
        self.student_extractor.eval()

        self.teacher_extractor = deepcopy(self.student_extractor)
        self.teacher_extractor.to(self.device)
        self.teacher_extractor.eval()
        return self.teacher_extractor
    
    def update_teacher(self, updated_student_extractor):
        """
        Update teacher extractor with EMA: teacher = momentum * teacher + (1 - momentum) * student.
        Also handles expansion when student model expands (new tokens/classes).

        Args:
            updated_student_extractor: student extractor after model update
        """
        self.student_extractor = updated_student_extractor
        self.student_extractor.to(self.device)
        self.student_extractor.eval()
        
        student_vocab_size = len(self.student_extractor.embed.vocab)
        teacher_vocab_size = len(self.teacher_extractor.embed.vocab)
        
        if student_vocab_size > teacher_vocab_size:
            new_tokens = [token for token in self.student_extractor.embed.vocab 
                         if token not in self.teacher_extractor.embed.vocab]
            self.teacher_extractor.embed.expand_vocab(new_tokens)
            self.teacher_extractor.to(self.device)
        
        # Update teacher's embed and LSTM weights
        with torch.no_grad():
            # Update weights for seen classes
            self.teacher_extractor.embed.embedding.weight.data[:teacher_vocab_size] = (
                self.momentum * self.teacher_extractor.embed.embedding.weight.data[:teacher_vocab_size] +
                (1 - self.momentum) * self.student_extractor.embed.embedding.weight.data[:teacher_vocab_size]
            )
            
            # If student expanded, copy weights for new classes from student extractor
            if student_vocab_size > teacher_vocab_size:
                self.teacher_extractor.embed.embedding.weight.data[teacher_vocab_size:] = (
                    self.student_extractor.embed.embedding.weight.data[teacher_vocab_size:]
                )
            
            # Update teacher's LSTM weights (EMA on parameters)
            for teacher_lstm_param, student_lstm_param in zip(
                self.teacher_extractor.lstm.parameters(),
                self.student_extractor.lstm.parameters()
            ):
                teacher_lstm_param.copy_(
                    self.momentum * teacher_lstm_param +
                    (1 - self.momentum) * student_lstm_param
                )
        self.teacher_extractor.to(self.device)
        self.teacher_extractor.eval()

    def extract_features(self, inputs):
        """
        Extract features using the teacher extractor.
        
        Args:
            inputs: Either a list of input tensors or a single batched tensor [B, T]
            
        Returns:
            features: Extracted features [B, hidden_dim]
        """
        self.teacher_extractor.eval()
        with torch.no_grad():
            if isinstance(inputs, list):
                inputs_tensor = torch.stack(inputs).to(self.device)
            else:
                inputs_tensor = inputs.to(self.device)
            features = self.teacher_extractor(inputs_tensor)
        return features
    
    def compute_current_window_statistics(self, window_dataloader):
        """
        Compute statistics for the current window.
        
        Args:
            window_dataloader: DataLoader for the current window
        """
        # Group inputs by activity labels
        grouped_inputs = defaultdict(list)  
        unseen_activities = set()  
        current_window_statistics = {}  

        for inputs, labels, _ in window_dataloader:
            for input_tensor, label_tensor in zip(inputs, labels):
                label = int(label_tensor.item())
                grouped_inputs[label].append(input_tensor)
        
        # Compute statistics (prototype, median, mad) for each activity label
        for label, inputs in grouped_inputs.items():
            if label not in self.observed_activities:
                unseen_activities.add(label)
                self.observed_activities.add(label)
            features = self.extract_features(inputs)
            prototype = features.mean(dim=0)
            median, mad = self._compute_median_and_mad(features, prototype)
            current_window_statistics[label] = {
                'prototype': prototype,
                'median': median,
                'mad': mad
            }
            if label not in self.activity_statistics:
                self.activity_statistics[label] = {}
            self.activity_statistics[label][self.window_id] = prototype

        self.window_statistics[self.window_id] = current_window_statistics
        return unseen_activities
    
    def _compute_median_and_mad(self, features, prototype):
        """
        Compute median and MAD from cosine distances between features and prototype.
        
        Args:
            features: Feature tensors [B, hidden_dim]
            prototype: Prototype tensor [hidden_dim]
            
        Returns:
            median: Median distance
            mad: Median Absolute Deviation
        """
        features = features.to(self.device)
        prototype = prototype.to(self.device)
        
        # Compute cosine distance and get median and MAD
        cos_sim = F.cosine_similarity(features, prototype.unsqueeze(0)).flatten().cpu().numpy()
        distances = 1.0 - cos_sim
        median = np.median(distances)
        mad = np.median(np.abs(distances - median))
        return float(median), float(mad)
    
    def _compute_drift_score(self, activity_idx, current_proto, prev_proto):
        """
        Compute drift score using cosine distance.
        
        Args:
            current_proto: Current window prototype (numpy array or tensor) [hidden_dim]
            prev_proto: Previous window prototype (numpy array or tensor) [hidden_dim]
            
        Returns:
            drift_score: Cosine distance
        """
        if not isinstance(current_proto, torch.Tensor):
            current_proto = torch.as_tensor(current_proto, dtype=torch.float32, device=self.device)
        else:
            current_proto = current_proto.to(self.device)
    
        if not isinstance(prev_proto, torch.Tensor):
            prev_proto = torch.as_tensor(prev_proto, dtype=torch.float32, device=self.device)
        else:
            prev_proto = prev_proto.to(self.device)

        cos_sim = F.cosine_similarity(current_proto.unsqueeze(0), prev_proto.unsqueeze(0)).item()
        drift_score = 1.0 - cos_sim
        return float(drift_score)
    
    def _compute_drift_threshold(self, activity_idx):
        """
        Compute drift threshold using a sliding window of past distance metrics for a given activity.
        
        Args:
            activity_idx: Activity index
            
        Returns:
            threshold: Drift threshold
        """
        past_window_ids = list(self.activity_statistics[activity_idx].keys())[:-1]
        if len(past_window_ids) > 3:
            past_window_ids = past_window_ids[-3:]
        
        past_medians = []
        past_mads = []
        for window_id in past_window_ids:
            if activity_idx in self.window_statistics[window_id]:
                past_medians.append(self.window_statistics[window_id][activity_idx]['median'])
                past_mads.append(self.window_statistics[window_id][activity_idx]['mad'])
        threshold = np.mean(past_medians) + self.k * np.mean(past_mads)
        return float(threshold)

    def detect_drifts(self, window_dataloader):
        """
        Detect all drifted activities (shifted and unseen) in the current window.
        
        Args:
            window_dataloader: DataLoader for the current window
        
        Returns:
            shifted_activities: Set of shifted activities
            unseen_activities: Set of unseen activities
        """
        
        self.window_id += 1
        unseen_activities = self.compute_current_window_statistics(window_dataloader)
        if self.window_id not in self.window_drift_scores:
            self.window_drift_scores[self.window_id] = {}
        
        unseen_activities_set = set()
        shifted_activities = set()
        not_shifted_activities = set()
        for activity_idx, statistics in self.window_statistics[self.window_id].items():
            current_proto = statistics['prototype']
            if len(self.activity_statistics[activity_idx]) > 1:
                prev_proto = list(self.activity_statistics[activity_idx].values())[-2]
            else:
                unseen_activities_set.add(activity_idx)
                continue

            drift_score = self._compute_drift_score(activity_idx, current_proto, prev_proto)
            threshold = self._compute_drift_threshold(activity_idx)
            if drift_score > threshold:
                self.window_drift_scores[self.window_id][activity_idx] = float(drift_score)
                shifted_activities.add(activity_idx)
            else:
                not_shifted_activities.add(activity_idx)
        print(f"Detected {len(shifted_activities)} shifted activities and {len(unseen_activities)} unseen activities")
        return unseen_activities, shifted_activities, not_shifted_activities