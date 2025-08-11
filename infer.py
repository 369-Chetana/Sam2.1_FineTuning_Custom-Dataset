import numpy as np
import torch
import cv2
import os
import json
from pathlib import Path
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import argparse
import matplotlib.pyplot as plt
from typing import List, Dict
import random

class SAM2AutoSegmentation:
    """
    Automatic segmentation with SAM2 - no prompts needed!
    Segments all objects in an image automatically
    """
    
    def __init__(self, model_cfg: str, base_checkpoint: str, finetuned_checkpoint: str = None):
        """
        Initialize SAM2 model for automatic segmentation
        
        Args:
            model_cfg: Path to SAM2.1 config file
            base_checkpoint: Path to base SAM2.1 checkpoint
            finetuned_checkpoint: Path to fine-tuned checkpoint (optional)
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load base SAM2.1 model
        print("Loading SAM2.1 model for automatic segmentation...")
        try:
            self.sam2_model = build_sam2(model_cfg, base_checkpoint, device=self.device)
            print(f"✓ Base model loaded successfully!")
        except Exception as e:
            print(f"✗ Error loading base model: {e}")
            raise
        
        # Load fine-tuned weights if provided
        if finetuned_checkpoint and os.path.exists(finetuned_checkpoint):
            print(f"Loading fine-tuned weights from: {finetuned_checkpoint}")
            self._load_finetuned_weights(finetuned_checkpoint)
        
        # Initialize automatic mask generator
        self.mask_generator = SAM2AutomaticMaskGenerator(
            model=self.sam2_model,
            points_per_side=32,           # Number of points per side for grid
            pred_iou_thresh=0.7,          # IoU threshold for mask filtering
            stability_score_thresh=0.92,  # Stability threshold
            crop_n_layers=1,              # Number of crop layers
            crop_n_points_downscale_factor=2,
            min_mask_region_area=100,     # Minimum mask area (pixels)
        )
        
        # Set model to evaluation mode
        self.sam2_model.eval()
        print("✓ Automatic mask generator ready!")
    
    def _load_finetuned_weights(self, checkpoint_path: str):
        """Load fine-tuned model weights"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                self.sam2_model.load_state_dict(checkpoint['model_state_dict'])
                print("✓ Fine-tuned model weights loaded successfully!")
                
                if 'config' in checkpoint:
                    config = checkpoint['config']
                    print(f"  Training config:")
                    print(f"    Frozen image encoder: {config.get('freeze_image_encoder', 'Unknown')}")
                    print(f"    Trainable params: {config.get('trainable_params', 'Unknown'):,}")
            else:
                self.sam2_model.load_state_dict(checkpoint)
                print("✓ Model weights loaded (direct state dict)")
                
        except Exception as e:
            print(f"⚠️ Warning: Could not load fine-tuned weights: {e}")
            print("Continuing with base model weights...")
    
    def segment_everything(self, image: np.ndarray) -> List[Dict]:
        """
        Automatically segment all objects in the image
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            
        Returns:
            List of mask dictionaries, each containing:
            - 'segmentation': boolean mask
            - 'area': mask area
            - 'bbox': bounding box [x, y, w, h]
            - 'predicted_iou': predicted IoU score
            - 'point_coords': point coordinates used
            - 'stability_score': stability score
            - 'crop_box': crop box coordinates
        """
        print("🔍 Analyzing image and generating masks...")
        
        try:
            masks = self.mask_generator.generate(image)
            print(f"✓ Generated {len(masks)} masks automatically!")
            return masks
        except Exception as e:
            print(f"Error in automatic segmentation: {e}")
            return []
    
    def segment_everything_from_path(self, image_path: str) -> Dict:
        """
        Segment everything in an image from file path
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with 'image', 'masks', and 'metadata'
        """
        # Load image
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise ValueError(f"Could not load image from: {image_path}")
        
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Generate masks
        masks = self.segment_everything(image_rgb)
        
        return {
            'image': image_rgb,
            'masks': masks,
            'metadata': {
                'image_path': image_path,
                'num_masks': len(masks),
                'image_shape': image_rgb.shape
            }
        }


def visualize_automatic_masks(image: np.ndarray, masks: List[Dict], 
                            max_masks: int = 10, save_path: str = None, show: bool = True):
    """
    Visualize automatically generated masks
    
    Args:
        image: Original RGB image
        masks: List of mask dictionaries from automatic generation
        max_masks: Maximum number of masks to display
        save_path: Path to save visualization
        show: Whether to display the plot
    """
    if len(masks) == 0:
        print("No masks to visualize!")
        return
    
    # Sort masks by area (largest first)
    sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)
    display_masks = sorted_masks[:max_masks]
    
    # Create visualization
    num_cols = min(4, len(display_masks) + 1)
    num_rows = (len(display_masks) + 1 + num_cols - 1) // num_cols
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(4 * num_cols, 4 * num_rows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title(f"Original Image\n({len(masks)} masks found)")
    axes[0].axis('off')
    
    # Individual masks
    for i, mask_data in enumerate(display_masks):
        if i + 1 >= len(axes):
            break
            
        # Create colored mask overlay
        mask = mask_data['segmentation']
        overlay = image.copy()
        
        # Generate random color for this mask
        color = np.random.rand(3) * 255
        overlay[mask] = overlay[mask] * 0.5 + color * 0.5
        
        axes[i + 1].imshow(overlay.astype(np.uint8))
        axes[i + 1].set_title(
            f"Mask {i+1}\n"
            f"Area: {mask_data['area']:,}\n"
            f"IoU: {mask_data.get('predicted_iou', 0):.2f}"
        )
        axes[i + 1].axis('off')
    
    # Hide unused subplots
    for i in range(len(display_masks) + 1, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_combined_mask_overlay(image: np.ndarray, masks: List[Dict], 
                               min_area: int = 100) -> np.ndarray:
    """
    Create a single overlay with all masks in different colors
    
    Args:
        image: Original RGB image
        masks: List of mask dictionaries
        min_area: Minimum area to include mask
        
    Returns:
        Image with colored mask overlays
    """
    overlay = image.copy().astype(np.float32)
    
    # Sort by area (largest first) for better visualization
    sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)
    
    for i, mask_data in enumerate(sorted_masks):
        if mask_data['area'] < min_area:
            continue
            
        mask = mask_data['segmentation']
        
        # Generate distinct color
        np.random.seed(i)  # Consistent colors
        color = np.random.rand(3) * 255
        
        # Apply colored overlay
        overlay[mask] = overlay[mask] * 0.7 + color * 0.3
    
    return overlay.astype(np.uint8)


def save_individual_masks(masks: List[Dict], output_dir: str, image_name: str):
    """
    Save each mask as a separate PNG file
    
    Args:
        masks: List of mask dictionaries
        output_dir: Output directory
        image_name: Base name for the image
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Sort masks by area
    sorted_masks = sorted(masks, key=lambda x: x['area'], reverse=True)
    
    for i, mask_data in enumerate(sorted_masks):
        mask = mask_data['segmentation'].astype(np.uint8) * 255
        
        # Save individual mask
        mask_filename = f"{image_name}_mask_{i:03d}_area_{mask_data['area']}.png"
        mask_path = output_path / mask_filename
        cv2.imwrite(str(mask_path), mask)
        
        print(f"  Saved: {mask_filename}")


def main():
    parser = argparse.ArgumentParser(description='SAM2 Automatic Segmentation (No Prompts)')
    parser.add_argument('--model_cfg', type=str, default='configs/sam2.1/sam2.1_hiera_l.yaml',
                       help='SAM2.1 model config file')
    parser.add_argument('--base_checkpoint', type=str, default='checkpoints/sam2.1_hiera_large.pt',
                       help='Base SAM2.1 checkpoint file')
    parser.add_argument('--finetuned_checkpoint', type=str, default=None,
                       help='Fine-tuned checkpoint file (optional)')
    
    # Input/Output
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--output_dir', type=str, default='./auto_seg_results',
                       help='Output directory for results')
    
    # Segmentation parameters
    parser.add_argument('--points_per_side', type=int, default=32,
                       help='Points per side for automatic grid')
    parser.add_argument('--pred_iou_thresh', type=float, default=0.7,
                       help='IoU threshold for filtering masks')
    parser.add_argument('--stability_score_thresh', type=float, default=0.92,
                       help='Stability score threshold')
    parser.add_argument('--min_mask_region_area', type=int, default=100,
                       help='Minimum mask area in pixels')
    
    # Visualization options
    parser.add_argument('--max_display_masks', type=int, default=10,
                       help='Maximum masks to show in visualization')
    parser.add_argument('--save_individual_masks', action='store_true',
                       help='Save each mask as separate PNG file')
    parser.add_argument('--no_show', action='store_true',
                       help='Don\'t display visualization (just save)')
    
    args = parser.parse_args()
    
    # Initialize automatic segmentation
    print("Initializing SAM2 Automatic Segmentation...")
    auto_seg = SAM2AutoSegmentation(
        model_cfg=args.model_cfg,
        base_checkpoint=args.base_checkpoint,
        finetuned_checkpoint=args.finetuned_checkpoint
    )
    
    # Update generator parameters
    auto_seg.mask_generator.points_per_side = args.points_per_side
    auto_seg.mask_generator.pred_iou_thresh = args.pred_iou_thresh
    auto_seg.mask_generator.stability_score_thresh = args.stability_score_thresh
    auto_seg.mask_generator.min_mask_region_area = args.min_mask_region_area
    
    print(f"\n🎯 Segmentation parameters:")
    print(f"   Points per side: {args.points_per_side}")
    print(f"   IoU threshold: {args.pred_iou_thresh}")
    print(f"   Stability threshold: {args.stability_score_thresh}")
    print(f"   Min area: {args.min_mask_region_area} pixels")
    
    # Run automatic segmentation
    print(f"\n🚀 Processing image: {args.image}")
    result = auto_seg.segment_everything_from_path(args.image)
    
    image = result['image']
    masks = result['masks']
    
    if len(masks) == 0:
        print("❌ No masks generated! Try adjusting the parameters.")
        return
    
    print(f"\n✅ Successfully generated {len(masks)} masks!")
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    image_name = Path(args.image).stem
    
    # Save results
    print(f"\n💾 Saving results to: {output_path}")
    
    # 1. Individual mask visualization
    vis_path = output_path / f"{image_name}_individual_masks.png"
    visualize_automatic_masks(
        image, masks, 
        max_masks=args.max_display_masks,
        save_path=str(vis_path), 
        show=not args.no_show
    )
    
    # 2. Combined overlay
    combined_overlay = create_combined_mask_overlay(image, masks)
    combined_path = output_path / f"{image_name}_combined_overlay.png"
    cv2.imwrite(str(combined_path), cv2.cvtColor(combined_overlay, cv2.COLOR_RGB2BGR))
    print(f"Combined overlay saved: {combined_path}")
    
    # 3. Save individual masks if requested
    if args.save_individual_masks:
        print(f"\n💾 Saving individual masks...")
        save_individual_masks(masks, str(output_path), image_name)
    
    # 4. Save metadata
    metadata = {
        'image_path': args.image,
        'num_masks': len(masks),
        'parameters': {
            'points_per_side': args.points_per_side,
            'pred_iou_thresh': args.pred_iou_thresh,
            'stability_score_thresh': args.stability_score_thresh,
            'min_mask_region_area': args.min_mask_region_area
        },
        'masks_info': [
            {
                'area': m['area'],
                'bbox': m['bbox'],
                'predicted_iou': m.get('predicted_iou', 0),
                'stability_score': m.get('stability_score', 0)
            }
            for m in masks
        ]
    }
    
    metadata_path = output_path / f"{image_name}_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n🎉 Automatic segmentation complete!")
    print(f"📊 Results summary:")
    print(f"   Total masks: {len(masks)}")
    print(f"   Largest mask area: {max(m['area'] for m in masks):,} pixels")
    print(f"   Smallest mask area: {min(m['area'] for m in masks):,} pixels")
    print(f"   Average IoU: {np.mean([m.get('predicted_iou', 0) for m in masks]):.3f}")


if __name__ == "__main__":
    main()