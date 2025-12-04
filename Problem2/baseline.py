# baseline.py
import os
import json
import torch

from torch.utils.data import DataLoader
from evaluate import compute_pck, extract_keypoints_from_heatmaps, visualize_predictions, _compute_normalization_lengths
from dataset import KeypointDataset
from model import HeatmapNet, RegressionNet
from train import train_heatmap_model, train_regression_model


class HeatmapNetNoSkip(HeatmapNet):
    def __init__(self, num_keypoints=5):
        super().__init__(num_keypoints=num_keypoints)
        # 重写 decoder 结构：不用 enc2/enc3 做 concat
        # 直接用 enc4 -> upsample -> conv
        self.dec4 = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),  # 8->16
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU(inplace=True),
            torch.nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),   # 16->32
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),
            torch.nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),    # 32->64
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(inplace=True),
        )
        # 替换 out_conv
        self.out_conv = torch.nn.Conv2d(32, self.num_keypoints, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d = self.dec4(e4)             # [B, 32, 64, 64]
        out = self.out_conv(d)
        return out


def ablation_study():
    """
    Conduct ablation studies on key hyperparameters.

    """

    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    train_image_dir = "./datasets/keypoints/train"
    val_image_dir   = "./datasets/keypoints/val"
    train_ann_path  = "./datasets/keypoints/train_annotations.json"
    val_ann_path    = "./datasets/keypoints/val_annotations.json"

    batch_size = 32
    num_epochs = 10

    sigmas = [1.0, 2.0, 3.0, 4.0]

    ablation_results = {
        "sigma": {},
        "skip_connections": {}
    }

    for sigma in sigmas:
        train_dataset = KeypointDataset(
            image_dir=train_image_dir,
            annotation_file=train_ann_path,
            output_type='heatmap',
            heatmap_size=64,
            sigma=sigma
        )
        val_dataset = KeypointDataset(
            image_dir=val_image_dir,
            annotation_file=val_ann_path,
            output_type='heatmap',
            heatmap_size=64,
            sigma=sigma
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        model = HeatmapNet(num_keypoints=5)
        history = train_heatmap_model(
            model, train_loader, val_loader,
            num_epochs=num_epochs,
            save_path=os.path.join(results_dir, f"heatmap_sigma_{sigma}.pth"),
            checkpoint_dir=os.path.join(results_dir, "checkpoints")
        )

        ablation_results["sigma"][str(sigma)] = history["val_loss"]

    # with skip
    train_dataset = KeypointDataset(
        image_dir=train_image_dir,
        annotation_file=train_ann_path,
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )
    val_dataset = KeypointDataset(
        image_dir=val_image_dir,
        annotation_file=val_ann_path,
        output_type='heatmap',
        heatmap_size=64,
        sigma=2.0
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model_with_skip = HeatmapNet(num_keypoints=5)
    hist_with_skip = train_heatmap_model(
        model_with_skip, train_loader, val_loader,
        num_epochs=num_epochs,
        save_path=os.path.join(results_dir, "heatmap_with_skip.pth"),
        checkpoint_dir=os.path.join(results_dir, "checkpoints")
    )

    # without skip
    model_no_skip = HeatmapNetNoSkip(num_keypoints=5)
    hist_no_skip = train_heatmap_model(
        model_no_skip, train_loader, val_loader,
        num_epochs=num_epochs,
        save_path=os.path.join(results_dir, "heatmap_no_skip.pth"),
        checkpoint_dir=os.path.join(results_dir, "checkpoints")
    )

    ablation_results["skip_connections"]["with"] = hist_with_skip["val_loss"]
    ablation_results["skip_connections"]["without"] = hist_no_skip["val_loss"]


    with open(os.path.join(results_dir, "ablation_results.json"), "w") as f:
        json.dump(ablation_results, f, indent=2)

    print("Ablation study results saved to results/ablation_results.json")

def analyze_failure_cases(num_samples=100):
    """
    Identify and visualize failure cases.

    Find examples where:
      1. Heatmap succeeds but regression fails
      2. Regression succeeds but heatmap fails
      3. Both methods fail
    """
    results_dir = "results"
    vis_dir = os.path.join(results_dir, "visualizations", "failures")
    os.makedirs(vis_dir, exist_ok=True)

    image_dir = "./datasets/keypoints/val"
    ann_path  = "./datasets/keypoints/val_annotations.json"

    dataset = KeypointDataset(
        image_dir=image_dir,
        annotation_file=ann_path,
        output_type='regression'
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    heatmap_model = HeatmapNet(num_keypoints=5)
    regression_model = RegressionNet(num_keypoints=5)

    heatmap_model.load_state_dict(torch.load(os.path.join(results_dir, "heatmap_model.pth"), map_location=device))
    regression_model.load_state_dict(torch.load(os.path.join(results_dir, "regression_model.pth"), map_location=device))

    heatmap_model.to(device).eval()
    regression_model.to(device).eval()

    image_size = 128
    heatmap_size = 64

    failure_info = []

    thr = 0.1  # 0.1 * bbox_diag

    for idx, (img, target_norm) in enumerate(loader):
        if idx >= num_samples:
            break

        # gt: [1, 5, 2] in image space (CPU)
        gt = target_norm.view(1, 5, 2) * image_size

        with torch.no_grad():
            img_in = img.to(device)

            # heatmap model
            hm = heatmap_model(img_in)
            # coords_hm: [1, 5, 2] in heatmap coords -> image coords
            coords_hm = extract_keypoints_from_heatmaps(hm) * (image_size / heatmap_size)  # [1, 5, 2]

            # regression model
            preds_reg_norm = regression_model(img_in)      # [1, 10]
            preds_reg_img = preds_reg_norm.view(1, 5, 2) * image_size  # [1, 5, 2]

        gt_all = gt.cpu()                     # [1, 5, 2]
        gt_single = gt_all[0]                 # [5, 2]

        coords_hm_cpu = coords_hm[0].cpu()    # [5, 2]
        preds_reg_cpu = preds_reg_img[0].cpu()  # [5, 2]


        norms = _compute_normalization_lengths(gt_all, normalize_by='bbox')  # [1]
        allowed = thr * norms[0]

        d_hm = torch.norm(coords_hm_cpu - gt_single, dim=-1).numpy()   # [5]
        d_reg = torch.norm(preds_reg_cpu - gt_single, dim=-1).numpy()  # [5]

        correct_hm = (d_hm <= allowed)
        correct_reg = (d_reg <= allowed)

        success_hm = correct_hm.mean() > 0.6
        success_reg = correct_reg.mean() > 0.6

        case_type = None
        if success_hm and (not success_reg):
            case_type = "hm_success_reg_fail"
        elif (not success_hm) and success_reg:
            case_type = "hm_fail_reg_success"
        elif (not success_hm) and (not success_reg):
            case_type = "both_fail"

        if case_type is not None:
            save_path_hm = os.path.join(vis_dir, f"idx{idx}_{case_type}_hm.png")
            save_path_reg = os.path.join(vis_dir, f"idx{idx}_{case_type}_reg.png")

            # visualize_predictions 里内部会再把 tensor -> numpy
            visualize_predictions(img, coords_hm_cpu, gt_single, save_path_hm)
            visualize_predictions(img, preds_reg_cpu, gt_single, save_path_reg)

            failure_info.append({
                "index": idx,
                "case_type": case_type
            })

    with open(os.path.join(results_dir, "failure_cases.json"), "w") as f:
        json.dump(failure_info, f, indent=2)

    print("Failure cases saved and visualized under results/visualizations/failures/")


if __name__ == "__main__":
    ablation_study()
    analyze_failure_cases()
