import numpy as np
import torch
import cv2
import os
import json
import random
from pathlib import Path
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from pycocotools import mask as mask_utils
import argparse
import gc
import matplotlib.pyplot as plt
from datetime import datetime
import logging
from contextlib import contextmanager

@contextmanager
def suppress_sam2_logs():
    """Context manager to suppress verbose SAM2 logs during image setting"""
    # Get the SAM2 loggers and temporarily set them to WARNING level
    sam2_loggers = [
        logging.getLogger('sam2'),
        logging.getLogger('sam2.sam2_image_predictor'),
        logging.getLogger('sam2.modeling'),
        logging.getLogger('sam2.modeling.sam2_base'),
    ]
    
    # Store original levels
    original_levels = {}
    for logger in sam2_loggers:
        original_levels[logger.name] = logger.level
        logger.setLevel(logging.WARNING)
    
    # Also suppress root logger temporarily if it's set to INFO
    root_logger = logging.getLogger()
    root_original_level = root_logger.level
    if root_original_level <= logging.INFO:
        root_logger.setLevel(logging.WARNING)
    
    try:
        yield
    finally:
        # Restore original levels
        for logger in sam2_loggers:
            logger.setLevel(original_levels[logger.name])
        root_logger.setLevel(root_original_level)


class SAM2DataLoader:
    """
    Enhanced data loader for SAM2.1 training with proper scaling, validation, and augmentation
    """
    
    def __init__(self, data_root: str, max_image_size: int = 1024, is_validation: bool = False):
        self.data_root = Path(data_root)
        self.max_image_size = max_image_size
        self.is_validation = is_validation
        self.data = []
        
        # Find all image-json pairs
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for img_path in self.data_root.iterdir():
            if img_path.suffix.lower() in image_extensions:
                json_path = img_path.with_suffix('.json')
                if json_path.exists():
                    self.data.append({
                        "image": str(img_path),
                        "annotation": str(json_path)
                    })
        
        print(f"Found {len(self.data)} image-annotation pairs in {'validation' if is_validation else 'training'} set")
    
    def read_batch(self, visualize_data=False):
        """Read random image and its annotations with proper validation"""
        max_retries = 10
        
        for _ in range(max_retries):
            try:
                # Select random image (or deterministic for validation)
                if self.is_validation:
                    idx = np.random.randint(len(self.data))
                else:
                    idx = np.random.randint(len(self.data))
                    
                ent = self.data[idx]
                img = cv2.imread(ent["image"])[...,::-1]  # BGR to RGB
                
                if img is None:
                    continue
                
                # Load JSON annotations
                with open(ent["annotation"], 'r') as f:
                    json_data = json.load(f)
                
                # Store original dimensions
                original_h, original_w = img.shape[:2]
                
                # Resize image
                r = np.min([self.max_image_size / img.shape[1], self.max_image_size / img.shape[0]])
                new_h, new_w = int(img.shape[0] * r), int(img.shape[1] * r)
                img = cv2.resize(img, (new_w, new_h))
                
                # Extract masks and points with proper scaling
                masks, points = self._extract_masks_and_points(
                    json_data, (original_h, original_w), (new_h, new_w), r
                )
                
                if len(masks) == 0:
                    continue
                
                # Validate masks and points
                valid_masks, valid_points = [], []
                for mask, point in zip(masks, points):
                    if self._validate_mask_and_point(mask, point, img.shape[:2]):
                        valid_masks.append(mask)
                        valid_points.append(point)
                
                if len(valid_masks) == 0:
                    continue
                
                # Limit number of objects for memory efficiency
                max_objects = 6 if not self.is_validation else 4
                if len(valid_masks) > max_objects:
                    indices = np.random.choice(len(valid_masks), max_objects, replace=False)
                    valid_masks = [valid_masks[i] for i in indices]
                    valid_points = [valid_points[i] for i in indices]
                
                # Convert to format similar to reference code
                # Combine all masks into a single binary mask
                binary_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
                for mask in valid_masks:
                    binary_mask = np.maximum(binary_mask, mask)
                
                # Use erosion to avoid boundary points (like reference code)
                eroded_mask = cv2.erode(binary_mask, np.ones((5, 5), np.uint8), iterations=1)
                coords = np.argwhere(eroded_mask > 0)
                
                if len(coords) == 0:
                    # Fallback to original mask
                    coords = np.argwhere(binary_mask > 0)
                    if len(coords) == 0:
                        continue
                
                # Select points inside the mask (similar to reference approach)
                final_points = []
                num_points = min(len(valid_masks), 4)  # Limit points
                
                for _ in range(num_points):
                    yx = coords[np.random.randint(len(coords))]
                    final_points.append([yx[1], yx[0]])  # [x, y] format
                
                # Format output similar to reference code
                binary_mask = np.expand_dims(binary_mask, axis=0)  # Shape (1, H, W)
                points_array = np.array(final_points)
                points_array = np.expand_dims(points_array, axis=1)  # Shape (N, 1, 2)
                
                if visualize_data:
                    self._visualize_data(img, binary_mask[0], points_array)
                
                return img, binary_mask, points_array, len(final_points)
                
            except Exception as e:
                print(f"Error loading data: {e}, retrying...")
                continue
        
        # Fallback: return None to indicate failure
        return None, None, None, 0
    
    def _visualize_data(self, img, mask, points):
        """Visualize the loaded data"""
        plt.figure(figsize=(15, 5))
        
        # Original Image
        plt.subplot(1, 3, 1)
        plt.title('Original Image')
        plt.imshow(img)
        plt.axis('off')
        
        # Segmentation Mask
        plt.subplot(1, 3, 2)
        plt.title('Binary Mask')
        plt.imshow(mask, cmap='gray')
        plt.axis('off')
        
        # Mask with Points
        plt.subplot(1, 3, 3)
        plt.title('Mask with Points')
        plt.imshow(mask, cmap='gray')
        colors = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
        for i, point in enumerate(points[:, 0]):  # Remove the extra dimension
            plt.scatter(point[0], point[1], c=colors[i % len(colors)], s=100, label=f'Point {i+1}')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    def _validate_mask_and_point(self, mask, point, img_shape):
        """Validate mask and point are properly formatted"""
        h, w = img_shape
        
        # Check mask
        if mask is None or mask.shape != (h, w):
            return False
        if not np.any(mask > 0):
            return False
        
        # Check point
        if point is None or len(point) != 2:
            return False
        x, y = point
        if x < 0 or x >= w or y < 0 or y >= h:
            return False
        if mask[int(y), int(x)] == 0:  # Point should be inside mask
            return False
            
        return True
    
    def _extract_masks_and_points(self, json_data, original_shape, new_shape, scale_factor):
        """Extract masks and points with proper scaling"""
        masks = []
        points = []
        
        # Handle different JSON formats
        annotations = []
        
        if 'annotations' in json_data:
            annotations = json_data['annotations']
        elif isinstance(json_data, list):
            annotations = json_data
        elif 'bbox' in json_data or 'segmentation' in json_data:
            annotations = [json_data]
        
        for ann in annotations:
            mask, point = self._process_annotation(ann, original_shape, new_shape, scale_factor)
            if mask is not None and point is not None:
                masks.append(mask)
                points.append(point)
        
        return masks, points
    
    def _process_annotation(self, ann, original_shape, new_shape, scale_factor):
        """Process annotation with proper coordinate handling"""
        orig_h, orig_w = original_shape
        new_h, new_w = new_shape
        
        mask = None
        
        # Create mask from segmentation or bbox
        if 'segmentation' in ann:
            if isinstance(ann['segmentation'], dict) and 'counts' in ann['segmentation']:
                # RLE format
                try:
                    rle = ann['segmentation'].copy()
                    rle['size'] = [orig_h, orig_w]
                    orig_mask = mask_utils.decode(rle)
                    # Resize mask to new dimensions
                    mask = cv2.resize(orig_mask.astype(np.uint8), (new_w, new_h), 
                                    interpolation=cv2.INTER_NEAREST)
                except:
                    mask = None
            elif isinstance(ann['segmentation'], list):
                # Polygon format
                mask = self._polygon_to_mask(ann['segmentation'], new_shape, scale_factor)
        
        # Fallback to bbox
        if mask is None and 'bbox' in ann:
            mask = self._bbox_to_mask(ann['bbox'], new_shape, scale_factor)
        
        if mask is None:
            return None, None
        
        # Ensure mask is binary
        mask = (mask > 0).astype(np.uint8)
        
        # Get valid point from mask
        coords = np.argwhere(mask > 0)
        if len(coords) == 0:
            return None, None
        
        # Choose random point inside mask
        yx = coords[np.random.randint(len(coords))]
        point = [float(yx[1]), float(yx[0])]  # [x, y] format
        
        return mask, point
    
    def _polygon_to_mask(self, polygons, img_shape, scale_factor):
        """Convert polygon to mask with proper scaling"""
        h, w = img_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        try:
            if isinstance(polygons[0], list):  # Multiple polygons
                for polygon in polygons:
                    pts = np.array(polygon).reshape((-1, 2))
                    pts = pts * scale_factor
                    pts = np.clip(pts, 0, [w-1, h-1])  # Ensure within bounds
                    pts = pts.astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)
            else:  # Single polygon
                pts = np.array(polygons).reshape((-1, 2))
                pts = pts * scale_factor
                pts = np.clip(pts, 0, [w-1, h-1])  # Ensure within bounds
                pts = pts.astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
            return mask
        except Exception as e:
            print(f"Polygon processing error: {e}")
            return None
    
    def _bbox_to_mask(self, bbox, img_shape, scale_factor):
        """Convert bbox to mask with proper scaling"""
        h, w = img_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        try:
            x, y, box_w, box_h = bbox
            # Apply scaling
            x = int(x * scale_factor)
            y = int(y * scale_factor)
            box_w = int(box_w * scale_factor)
            box_h = int(box_h * scale_factor)
            
            # Ensure bounds
            x1 = max(0, min(x, w-1))
            y1 = max(0, min(y, h-1))
            x2 = max(x1, min(x + box_w, w))
            y2 = max(y1, min(y + box_h, h))
            
            mask[y1:y2, x1:x2] = 1
            return mask
        except Exception as e:
            print(f"Bbox processing error: {e}")
            return None


def setup_training(predictor, freeze_image_encoder=True):
    """Setup training with proper gradient configuration"""
    
    # Freeze image encoder
    if freeze_image_encoder:
        predictor.model.image_encoder.eval()
        for param in predictor.model.image_encoder.parameters():
            param.requires_grad = False
        print("✓ Image encoder FROZEN")
    else:
        predictor.model.image_encoder.train()
        print("⚠️  Image encoder UNFROZEN")
    
    # Enable training for decoder components
    predictor.model.sam_mask_decoder.train(True)
    predictor.model.sam_prompt_encoder.train(True)
    
    for param in predictor.model.sam_mask_decoder.parameters():
        param.requires_grad = True
    for param in predictor.model.sam_prompt_encoder.parameters():
        param.requires_grad = True
    
    print("✓ Mask decoder enabled for training")
    print("✓ Prompt encoder enabled for training")
    
    # Count parameters
    total_params = sum(p.numel() for p in predictor.model.parameters())
    trainable_params = sum(p.numel() for p in predictor.model.parameters() if p.requires_grad)
    
    print(f"📊 Model parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,} ({100*trainable_params/total_params:.1f}%)")
    
    return trainable_params, total_params


def compute_loss_and_iou(pred_mask, gt_mask, pred_scores=None):
    """Compute loss and IoU with broadcasting-friendly approach"""
    # Apply sigmoid to get probabilities
    pred_probs = torch.sigmoid(pred_mask)
    
    # Segmentation loss using manual computation (allows broadcasting)
    seg_loss = (-gt_mask * torch.log(pred_probs + 1e-6) - 
                (1 - gt_mask) * torch.log(1 - pred_probs + 1e-6)).mean()
    
    # Dice loss for better overlap optimization (with broadcasting)
    smooth = 1e-6
    pred_flat = pred_probs.view(pred_probs.size(0), -1)
    gt_flat = gt_mask.view(gt_mask.size(0), -1)
    
    # Handle dimension mismatch for dice calculation
    if pred_flat.size(0) != gt_flat.size(0):
        if gt_flat.size(0) == 1 and pred_flat.size(0) > 1:
            gt_flat = gt_flat.repeat(pred_flat.size(0), 1)
        elif pred_flat.size(0) == 1 and gt_flat.size(0) > 1:
            gt_flat = gt_flat[:1]
    
    intersection = (pred_flat * gt_flat).sum(1)
    dice = (2. * intersection + smooth) / (pred_flat.sum(1) + gt_flat.sum(1) + smooth)
    dice_loss = 1 - dice.mean()
    
    # Combined segmentation loss (70% BCE, 30% Dice)
    total_seg_loss = 0.7 * seg_loss + 0.3 * dice_loss
    
    # IoU calculation (similar to reference, uses broadcasting)
    pred_binary = (pred_probs > 0.5).float()
    inter = (gt_mask * pred_binary).sum(1).sum(1)
    iou = inter / (gt_mask.sum(1).sum(1) + pred_binary.sum(1).sum(1) - inter + 1e-6)
    
    # Score loss if predictions are available
    score_loss = 0.0
    if pred_scores is not None:
        # Handle potential dimension mismatch
        target_iou = iou
        if pred_scores.shape[0] != target_iou.shape[0]:
            if target_iou.shape[0] == 1 and pred_scores.shape[0] > 1:
                target_iou = target_iou.repeat(pred_scores.shape[0])
            elif pred_scores.shape[0] == 1 and target_iou.shape[0] > 1:
                pred_scores = pred_scores.repeat(target_iou.shape[0], 1)
        
        score_loss = torch.abs(pred_scores[:, 0] - target_iou.detach()).mean()
    
    return total_seg_loss, score_loss, iou


def validate_model(predictor, val_loader, num_val_steps=50):
    """Validation function with improved loss computation"""
    predictor.model.eval()
    val_ious = []
    val_losses = []
    
    with torch.no_grad():
        for _ in range(num_val_steps):
            image, mask, input_point, num_masks = val_loader.read_batch()
            
            if image is None or mask is None or num_masks == 0:
                continue
                
            try:
                input_label = np.ones((num_masks, 1))
                
                with suppress_sam2_logs():
                    predictor.set_image(image)
                mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
                    input_point, input_label, box=None, mask_logits=None, normalize_coords=True
                )
                
                if unnorm_coords is None or labels is None:
                    continue
                
                sparse_embeddings, dense_embeddings = predictor.model.sam_prompt_encoder(
                    points=(unnorm_coords, labels), boxes=None, masks=None
                )
                
                batched_mode = unnorm_coords.shape[0] > 1
                high_res_features = [feat_level[-1].unsqueeze(0) for feat_level in predictor._features["high_res_feats"]]
                
                low_res_masks, prd_scores, _, _ = predictor.model.sam_mask_decoder(
                    image_embeddings=predictor._features["image_embed"][-1].unsqueeze(0),
                    image_pe=predictor.model.sam_prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=True,
                    repeat_image=batched_mode,
                    high_res_features=high_res_features,
                )
                
                prd_masks = predictor._transforms.postprocess_masks(low_res_masks, predictor._orig_hw[-1])
                
                gt_mask = torch.tensor(mask.astype(np.float32)).cuda()
                pred_mask = prd_masks[:, 0]
                
                seg_loss, score_loss, iou = compute_loss_and_iou(pred_mask, gt_mask, prd_scores)
                total_loss = seg_loss + score_loss * 0.1
                
                val_losses.append(total_loss.item())
                val_ious.extend(iou.cpu().numpy())
                
            except Exception as e:
                continue
    
    # Restore training mode
    predictor.model.sam_mask_decoder.train(True)
    predictor.model.sam_prompt_encoder.train(True)
    
    if len(val_ious) > 0:
        return np.mean(val_losses), np.mean(val_ious)
    else:
        return float('inf'), 0.0


def setup_logging(output_dir):
    """Setup logging with SAM2 log suppression"""
    log_file = os.path.join(output_dir, f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    # Configure main logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True  # Force reconfiguration
    )
    
    # Suppress verbose SAM2 logs
    sam2_loggers = [
        'sam2',
        'sam2.sam2_image_predictor',
        'sam2.modeling',
        'sam2.modeling.sam2_base',
    ]
    
    for logger_name in sam2_loggers:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    
    return logging.getLogger(__name__)


def train_sam21_enhanced(data_root, val_data_root, model_cfg, checkpoint, num_steps, output_dir, 
                        freeze_image_encoder=True, learning_rate=1e-4, max_image_size=1024,
                        accumulation_steps=4, validation_interval=500, warmup_steps=200):
    """
    Enhanced SAM2.1 training with validation and improved techniques
    """
    
    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    # Create output directory and setup logging
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logging(output_dir)
    
    logger.info("🔇 SAM2 verbose logs suppressed for cleaner output")
    
    # Initialize data loaders
    train_loader = SAM2DataLoader(data_root, max_image_size=max_image_size, is_validation=False)
    val_loader = SAM2DataLoader(val_data_root, max_image_size=max_image_size, is_validation=True)
    
    if len(train_loader.data) == 0:
        logger.error("No training data found! Please check your data directory.")
        return
        
    if len(val_loader.data) == 0:
        logger.warning("No validation data found!")
        val_loader = None
    
    # Load model
    logger.info("Loading SAM2.1 model...")
    try:
        sam2_model = build_sam2(model_cfg, checkpoint, device="cuda")
        logger.info("✓ SAM2.1 model loaded successfully!")
    except Exception as e:
        logger.error(f"✗ Error loading SAM2.1 model: {e}")
        return
        
    predictor = SAM2ImagePredictor(sam2_model)
    
    # Setup training
    logger.info("🔧 Configuring training...")
    trainable_params, total_params = setup_training(predictor, freeze_image_encoder)
    
    # Optimizer and scheduler (similar to reference code)
    trainable_parameters = [p for p in predictor.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params=trainable_parameters,
        lr=learning_rate,
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    # Learning rate scheduler with warmup
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps  # Linear warmup
        else:
            # Cosine decay after warmup
            progress = (step - warmup_steps) / (num_steps - warmup_steps)
            return 0.5 * (1 + np.cos(np.pi * progress))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # Mixed precision scaler (updated API)
    scaler = torch.amp.GradScaler('cuda')
    
    logger.info(f"🚀 Starting training for {num_steps} steps...")
    logger.info(f"📊 Image size: {max_image_size}x{max_image_size}")
    logger.info(f"📊 Learning rate: {learning_rate}")
    logger.info(f"📊 Accumulation steps: {accumulation_steps}")
    logger.info(f"📊 Warmup steps: {warmup_steps}")
    
    # Training metrics
    running_iou = 0.0
    running_loss = 0.0
    mean_iou = 0.0
    best_val_iou = 0.0
    log_interval = 100
    
    # Training loop
    try:
        for step in range(1, num_steps + 1):
            with torch.amp.autocast('cuda'):
                # Load data
                image, mask, input_point, num_masks = train_loader.read_batch()
                
                if image is None or mask is None or num_masks == 0:
                    continue
                
                input_label = np.ones((num_masks, 1))
                
                if not isinstance(input_point, np.ndarray) or not isinstance(input_label, np.ndarray):
                    continue
                if input_point.size == 0 or input_label.size == 0:
                    continue
                
                # Set image
                with suppress_sam2_logs():
                    with torch.no_grad() if freeze_image_encoder else torch.enable_grad():
                        predictor.set_image(image)
                
                # Prepare prompts
                mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
                    input_point, input_label, box=None, mask_logits=None, normalize_coords=True
                )
                
                if unnorm_coords is None or labels is None or unnorm_coords.shape[0] == 0:
                    continue
                
                # Forward pass
                sparse_embeddings, dense_embeddings = predictor.model.sam_prompt_encoder(
                    points=(unnorm_coords, labels), boxes=None, masks=None
                )
                
                batched_mode = unnorm_coords.shape[0] > 1
                high_res_features = [feat_level[-1].unsqueeze(0) for feat_level in predictor._features["high_res_feats"]]
                
                low_res_masks, prd_scores, _, _ = predictor.model.sam_mask_decoder(
                    image_embeddings=predictor._features["image_embed"][-1].unsqueeze(0),
                    image_pe=predictor.model.sam_prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=True,
                    repeat_image=batched_mode,
                    high_res_features=high_res_features,
                )
                
                prd_masks = predictor._transforms.postprocess_masks(low_res_masks, predictor._orig_hw[-1])
                
                # Convert to tensors
                gt_mask = torch.tensor(mask.astype(np.float32)).cuda()
                pred_mask = prd_masks[:, 0]
                
                # Compute losses with improved weighting
                seg_loss, score_loss, iou = compute_loss_and_iou(pred_mask, gt_mask, prd_scores)
                loss = seg_loss + score_loss * 0.1
                
                # Gradient accumulation (from reference code)
                loss = loss / accumulation_steps
                scaler.scale(loss).backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
                
                if step % accumulation_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    predictor.model.zero_grad()
                    
                    # Update scheduler after optimizer step
                    scheduler.step()
                
                # Update metrics (exponential moving average like reference)
                if step == 1:
                    mean_iou = 0
                mean_iou = mean_iou * 0.99 + 0.01 * np.mean(iou.cpu().detach().numpy())
                
                running_loss += loss.item() * accumulation_steps
                running_iou += np.mean(iou.cpu().detach().numpy())
                
                # Logging
                if step % log_interval == 0:
                    avg_loss = running_loss / log_interval
                    avg_iou = running_iou / log_interval
                    current_lr = optimizer.param_groups[0]['lr']  # Get actual current LR
                    
                    logger.info(f"Step {step:5d}: Loss={avg_loss:.4f}, IoU={avg_iou:.4f}, Mean IoU={mean_iou:.4f}, LR={current_lr:.6f}")
                    
                    running_loss = 0.0
                    running_iou = 0.0
                
                # Validation
                if val_loader is not None and step % validation_interval == 0:
                    val_loss, val_iou = validate_model(predictor, val_loader)
                    logger.info(f"Validation - Loss: {val_loss:.4f}, IoU: {val_iou:.4f}")
                    
                    # Save best model
                    if val_iou > best_val_iou:
                        best_val_iou = val_iou
                        best_path = os.path.join(output_dir, "sam21_best_model.pth")
                        torch.save({
                            'model_state_dict': predictor.model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'val_iou': best_val_iou,
                            'step': step,
                            'config': {
                                'freeze_image_encoder': freeze_image_encoder,
                                'learning_rate': learning_rate,
                                'max_image_size': max_image_size,
                                'accumulation_steps': accumulation_steps,
                                'warmup_steps': warmup_steps
                            }
                        }, best_path)
                        logger.info(f"✓ New best model saved: {best_path}")
                
                # Save checkpoints
                if step % 1000 == 0:
                    checkpoint_path = os.path.join(output_dir, f"sam21_step_{step}.pth")
                    torch.save({
                        'model_state_dict': predictor.model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'mean_iou': mean_iou,
                        'step': step
                    }, checkpoint_path)
                    logger.info(f"✓ Checkpoint saved: {checkpoint_path}")
                    
                    # Clear cache
                    torch.cuda.empty_cache()
                    gc.collect()
                
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Save final model
        final_path = os.path.join(output_dir, "sam21_final_model.pth")
        torch.save({
            'model_state_dict': predictor.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'final_mean_iou': mean_iou,
            'best_val_iou': best_val_iou,
            'total_steps': num_steps,
            'config': {
                'freeze_image_encoder': freeze_image_encoder,
                'learning_rate': learning_rate,
                'max_image_size': max_image_size,
                'accumulation_steps': accumulation_steps,
                'warmup_steps': warmup_steps
            }
        }, final_path)
        
        logger.info(f"🎉 Training completed!")
        logger.info(f"✓ Final model saved: {final_path}")
        logger.info(f"✓ Final mean IoU: {mean_iou:.4f}")
        logger.info(f"✓ Best validation IoU: {best_val_iou:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Enhanced SAM2.1 Fine-tuning with Validation')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Training directory containing images and JSON files')
    parser.add_argument('--val_data_root', type=str, required=True,
                       help='Validation directory containing images and JSON files')
    parser.add_argument('--model_cfg', type=str, default='configs/sam2.1/sam2.1_hiera_l.yaml',
                       help='SAM2.1 model config file')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/sam2.1_hiera_large.pt',
                       help='SAM2.1 checkpoint file')
    parser.add_argument('--num_steps', type=int, default=5000,
                       help='Number of training steps')
    parser.add_argument('--output_dir', type=str, default='./checkpoints_enhanced',
                       help='Output directory for checkpoints')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--max_image_size', type=int, default=1024,
                       help='Maximum image size')
    parser.add_argument('--accumulation_steps', type=int, default=4,
                       help='Gradient accumulation steps')
    parser.add_argument('--validation_interval', type=int, default=500,
                       help='Validation interval in steps')
    parser.add_argument('--warmup_steps', type=int, default=200,
                       help='Number of warmup steps')
    parser.add_argument('--unfreeze_image_encoder', action='store_true',
                       help='Unfreeze image encoder')
    
    args = parser.parse_args()
    
    # Start training
    train_sam21_enhanced(
        data_root=args.data_root,
        val_data_root=args.val_data_root,
        model_cfg=args.model_cfg,
        checkpoint=args.checkpoint,
        num_steps=args.num_steps,
        output_dir=args.output_dir,
        freeze_image_encoder=not args.unfreeze_image_encoder,
        learning_rate=args.learning_rate,
        max_image_size=args.max_image_size,
        accumulation_steps=args.accumulation_steps,
        validation_interval=args.validation_interval,
        warmup_steps=args.warmup_steps
    )


if __name__ == "__main__":
    main()