# YOLOv11 Model Inference and Visualization - Local Implementation

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime
from collections import defaultdict, Counter
import pandas as pd
from tqdm import tqdm
import argparse

# Import YOLO
from ultralytics import YOLO

# Set matplotlib backend for better display
plt.style.use('default')

class YOLOInferenceVisualizer:
    """
    A comprehensive class for running inference and visualization with YOLOv11 model
    """
    
    def __init__(self, model_path, confidence_threshold=0.5, iou_threshold=0.45):
        """
        Initialize the YOLO model and parameters
        
        Args:
            model_path (str): Path to your fine-tuned model weights (.pt file)
            confidence_threshold (float): Minimum confidence for detections
            iou_threshold (float): IoU threshold for NMS
        """
        print(f"Loading YOLOv11 model from: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        
        # Get class names from model
        self.class_names = self.model.names
        print(f"Loaded model with {len(self.class_names)} classes: {list(self.class_names.values())}")
        
        # Initialize statistics
        self.detection_stats = defaultdict(int)
        self.confidence_stats = defaultdict(list)
        
        # Create color palette for classes
        self.colors = self._generate_colors(len(self.class_names))
        
    def _generate_colors(self, num_classes):
        """Generate distinct colors for each class"""
        colors = []
        for i in range(num_classes):
            hue = i / num_classes
            rgb = plt.cm.Set3(hue)[:3]  # Get RGB values
            bgr = tuple(int(c * 255) for c in rgb[::-1])  # Convert to BGR for OpenCV
            colors.append(bgr)
        return colors
    
    def run_inference_single(self, image_path, save_path=None, show_labels=True, show_conf=True):
        """
        Run inference on a single image
        
        Args:
            image_path (str): Path to input image
            save_path (str): Path to save annotated image
            show_labels (bool): Whether to show class labels
            show_conf (bool): Whether to show confidence scores
            
        Returns:
            dict: Detection results with bounding boxes, classes, and confidences
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image from {image_path}")
            return None
        
        # Run inference
        results = self.model(image_path, conf=self.conf_threshold, iou=self.iou_threshold)
        result = results[0]  # Get first result
        
        # Extract detections
        detections = {
            'boxes': [],
            'classes': [],
            'confidences': [],
            'class_names': []
        }
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            
            for i, (box, cls, conf) in enumerate(zip(boxes, classes, confidences)):
                x1, y1, x2, y2 = box.astype(int)
                class_name = self.class_names[cls]
                
                detections['boxes'].append([x1, y1, x2, y2])
                detections['classes'].append(cls)
                detections['confidences'].append(conf)
                detections['class_names'].append(class_name)
                
                # Update statistics
                self.detection_stats[class_name] += 1
                self.confidence_stats[class_name].append(conf)
                
                # Draw bounding box
                color = self.colors[cls]
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                
                # Create label
                label_parts = []
                if show_labels:
                    label_parts.append(class_name)
                if show_conf:
                    label_parts.append(f"{conf:.2f}")
                
                if label_parts:
                    label = " ".join(label_parts)
                    
                    # Calculate text size
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    thickness = 2
                    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                    
                    # Draw label background
                    cv2.rectangle(image, (x1, y1 - text_height - 10), 
                                (x1 + text_width, y1), color, -1)
                    
                    # Draw label text
                    cv2.putText(image, label, (x1, y1 - 5), font, font_scale, 
                              (255, 255, 255), thickness)
        
        # Save annotated image
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, image)
        
        return detections, image
    
    def run_inference_batch(self, input_dir, output_dir, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
        """
        Run inference on a batch of images
        
        Args:
            input_dir (str): Directory containing input images
            output_dir (str): Directory to save annotated images
            extensions (tuple): Supported image extensions
            
        Returns:
            dict: Comprehensive results for all images
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all image files
        image_files = []
        for ext in extensions:
            image_files.extend(Path(input_dir).glob(f"*{ext}"))
            image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
        
        print(f"Found {len(image_files)} images to process")
        
        if not image_files:
            print("No images found in the input directory!")
            return {}
        
        # Process all images
        all_results = {}
        processed_count = 0
        
        for img_path in tqdm(image_files, desc="Processing images"):
            img_name = img_path.name
            output_path = os.path.join(output_dir, f"detected_{img_name}")
            
            try:
                detections, annotated_image = self.run_inference_single(
                    str(img_path), output_path, show_labels=True, show_conf=True
                )
                
                if detections:
                    all_results[img_name] = detections
                    processed_count += 1
                
            except Exception as e:
                print(f"Error processing {img_name}: {e}")
                continue
        
        print(f"Successfully processed {processed_count}/{len(image_files)} images")
        
        # Save results summary
        self._save_results_summary(all_results, output_dir)
        
        return all_results
    
    def _save_results_summary(self, results, output_dir):
        """Save detection results to JSON file"""
        summary_path = os.path.join(output_dir, "detection_summary.json")
        
        # Convert numpy types to Python native types for JSON serialization
        json_results = {}
        for img_name, detections in results.items():
            json_results[img_name] = {
                'boxes': [[int(x) for x in box] for box in detections['boxes']],
                'classes': [int(cls) for cls in detections['classes']],
                'confidences': [float(conf) for conf in detections['confidences']],
                'class_names': detections['class_names']
            }
        
        with open(summary_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"Results summary saved to: {summary_path}")
    
    def create_statistics_report(self, output_dir):
        """
        Create comprehensive statistics and visualizations
        
        Args:
            output_dir (str): Directory to save statistics
        """
        print("Generating statistics report...")
        
        stats_dir = os.path.join(output_dir, "statistics")
        os.makedirs(stats_dir, exist_ok=True)
        
        # 1. Detection count by class
        self._plot_detection_counts(stats_dir)
        
        # 2. Confidence distribution
        self._plot_confidence_distribution(stats_dir)
        
        # 3. Average confidence by class
        self._plot_average_confidence(stats_dir)
        
        # 4. Create detailed report
        self._create_text_report(stats_dir)
        
        print(f"Statistics saved to: {stats_dir}")
    
    def _plot_detection_counts(self, stats_dir):
        """Plot detection counts by class"""
        if not self.detection_stats:
            return
        
        plt.figure(figsize=(12, 6))
        classes = list(self.detection_stats.keys())
        counts = list(self.detection_stats.values())
        
        bars = plt.bar(classes, counts, color='skyblue', edgecolor='navy', alpha=0.7)
        plt.title('Detection Counts by Class', fontsize=16, fontweight='bold')
        plt.xlabel('Classes', fontsize=12)
        plt.ylabel('Number of Detections', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(stats_dir, 'detection_counts.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_confidence_distribution(self, stats_dir):
        """Plot confidence score distributions"""
        if not self.confidence_stats:
            return
        
        plt.figure(figsize=(14, 8))
        
        # Prepare data for box plot
        conf_data = []
        labels = []
        
        for class_name, confidences in self.confidence_stats.items():
            conf_data.extend(confidences)
            labels.extend([class_name] * len(confidences))
        
        # Create DataFrame for seaborn
        df = pd.DataFrame({'Class': labels, 'Confidence': conf_data})
        
        # Create box plot
        plt.subplot(2, 1, 1)
        sns.boxplot(data=df, x='Class', y='Confidence', palette='Set2')
        plt.title('Confidence Score Distribution by Class', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Confidence Score')
        
        # Create histogram
        plt.subplot(2, 1, 2)
        plt.hist(conf_data, bins=30, alpha=0.7, color='lightgreen', edgecolor='darkgreen')
        plt.title('Overall Confidence Score Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.axvline(np.mean(conf_data), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(conf_data):.3f}')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(stats_dir, 'confidence_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_average_confidence(self, stats_dir):
        """Plot average confidence by class"""
        if not self.confidence_stats:
            return
        
        avg_conf = {}
        for class_name, confidences in self.confidence_stats.items():
            avg_conf[class_name] = np.mean(confidences)
        
        plt.figure(figsize=(12, 6))
        classes = list(avg_conf.keys())
        averages = list(avg_conf.values())
        
        bars = plt.bar(classes, averages, color='lightcoral', edgecolor='darkred', alpha=0.7)
        plt.title('Average Confidence Score by Class', fontsize=16, fontweight='bold')
        plt.xlabel('Classes', fontsize=12)
        plt.ylabel('Average Confidence', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bar, avg in zip(bars, averages):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{avg:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(stats_dir, 'average_confidence.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_text_report(self, stats_dir):
        """Create detailed text report"""
        report_path = os.path.join(stats_dir, 'detection_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("YOLOv11 Detection Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Model info
            f.write("Model Information:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Classes: {list(self.class_names.values())}\n")
            f.write(f"Confidence threshold: {self.conf_threshold}\n")
            f.write(f"IoU threshold: {self.iou_threshold}\n\n")
            
            # Detection statistics
            f.write("Detection Statistics:\n")
            f.write("-" * 20 + "\n")
            total_detections = sum(self.detection_stats.values())
            f.write(f"Total detections: {total_detections}\n\n")
            
            for class_name, count in sorted(self.detection_stats.items()):
                percentage = (count / total_detections) * 100 if total_detections > 0 else 0
                avg_conf = np.mean(self.confidence_stats[class_name])
                f.write(f"{class_name}:\n")
                f.write(f"  Count: {count} ({percentage:.1f}%)\n")
                f.write(f"  Average confidence: {avg_conf:.3f}\n")
                f.write(f"  Min confidence: {min(self.confidence_stats[class_name]):.3f}\n")
                f.write(f"  Max confidence: {max(self.confidence_stats[class_name]):.3f}\n\n")
    
    def create_sample_grid(self, input_dir, output_dir, grid_size=(4, 4), max_images=16):
        """
        Create a grid of sample detection results
        
        Args:
            input_dir (str): Directory with original images
            output_dir (str): Directory with annotated images
            grid_size (tuple): Grid dimensions (rows, cols)
            max_images (int): Maximum number of images to include
        """
        # Get annotated images
        annotated_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            annotated_files.extend(Path(output_dir).glob(f"detected_*{ext}"))
        
        if not annotated_files:
            print("No annotated images found for grid creation!")
            return
        
        # Select random sample
        sample_size = min(len(annotated_files), max_images)
        selected_files = np.random.choice(annotated_files, sample_size, replace=False)
        
        # Create grid
        rows, cols = grid_size
        fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4))
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
        
        for i, img_path in enumerate(selected_files):
            if i >= len(axes):
                break
                
            # Read and display image
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            axes[i].imshow(img_rgb)
            axes[i].set_title(f"{img_path.name}", fontsize=10)
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(len(selected_files), len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('Sample Detection Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'sample_grid.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Sample grid saved to: {os.path.join(output_dir, 'sample_grid.png')}")

# Main execution function
def main():
    """Main function to run inference and visualization"""
    
    # Configuration - UPDATE THESE PATHS
    MODEL_PATH = "/Users/baqir/Projects (Jupyter)/FSD Capstone Project/saved_models/object_detection_model/yolo11m.pt"  # Path to your trained model
    INPUT_DIR = "/Users/baqir/Projects (Jupyter)/FSD Capstone Project/data/driving_dataset2"     # Directory with images to test
    OUTPUT_DIR = "inference_results"      # Output directory for results
    
    # Parameters
    CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for detections
    IOU_THRESHOLD = 0.45       # IoU threshold for NMS
    
    print("="*60)
    print("YOLOv11 Inference and Visualization")
    print("="*60)
    
    # Validate paths
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        print("Please update MODEL_PATH with the correct path to your .pt file")
        return
    
    if not os.path.exists(INPUT_DIR):
        print(f"Error: Input directory not found at {INPUT_DIR}")
        print("Please update INPUT_DIR with the correct path to your test images")
        return
    
    # Initialize visualizer
    visualizer = YOLOInferenceVisualizer(
        model_path=MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        iou_threshold=IOU_THRESHOLD
    )
    
    # Run batch inference
    print(f"\nRunning inference on images in: {INPUT_DIR}")
    results = visualizer.run_inference_batch(INPUT_DIR, OUTPUT_DIR)
    
    if results:
        # Create statistics
        print("\nGenerating statistics and visualizations...")
        visualizer.create_statistics_report(OUTPUT_DIR)
        
        # Create sample grid
        print("\nCreating sample grid...")
        visualizer.create_sample_grid(INPUT_DIR, OUTPUT_DIR)
        
        print(f"\n✅ Inference completed successfully!")
        print(f"📁 Results saved to: {OUTPUT_DIR}")
        print(f"📊 Statistics available in: {OUTPUT_DIR}/statistics/")
        print(f"🖼️  Annotated images in: {OUTPUT_DIR}/")
    else:
        print("❌ No detections found or processing failed!")

# Example usage functions
def run_single_image_example():
    """Example: Run inference on a single image"""
    MODEL_PATH = "path/to/your/best.pt"
    IMAGE_PATH = "/Users/baqir/Projects (Jupyter)/FSD Capstone Project/data/driving_dataset2/513.jpg"
    OUTPUT_PATH = "output/detected_image.jpg"
    
    visualizer = YOLOInferenceVisualizer(MODEL_PATH)
    detections, annotated_img = visualizer.run_inference_single(
        IMAGE_PATH, OUTPUT_PATH, show_labels=True, show_conf=True
    )
    
    print(f"Found {len(detections['boxes'])} detections")
    for i, class_name in enumerate(detections['class_names']):
        conf = detections['confidences'][i]
        print(f"- {class_name}: {conf:.3f}")

def run_custom_parameters_example():
    """Example: Run with custom parameters"""
    MODEL_PATH = "path/to/your/best.pt"
    INPUT_DIR = "path/to/test/images"
    OUTPUT_DIR = "custom_inference_results"
    
    # Custom parameters
    visualizer = YOLOInferenceVisualizer(
        model_path=MODEL_PATH,
        confidence_threshold=0.3,  # Lower confidence
        iou_threshold=0.5          # Higher IoU threshold
    )
    
    results = visualizer.run_inference_batch(INPUT_DIR, OUTPUT_DIR)
    visualizer.create_statistics_report(OUTPUT_DIR)

if __name__ == "__main__":
    main()