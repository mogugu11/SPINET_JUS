import os
import sys
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.linalg import hadamard
from skimage.metrics import structural_similarity
from torch.utils.data import Dataset

try:
    from .SPInet import SPINet, compute_batch_psnr
except ImportError:
    from SPInet import SPINet, compute_batch_psnr


class UnsupervisedSPIDataset(Dataset):
    """
    X 数据格式来自 data_generate_test.py:
    [N, 32, 32, 32] = 30 个观测通道 + shift_x + shift_y
    Y 可选，仅用于监控 PSNR，不参与非监督损失。
    """

    def __init__(self, x_data, y_data=None, shift_scale=1.0):
        if x_data.ndim != 4 or x_data.shape[-1] < 32:
            raise ValueError("x_data 应为 [N, H, W, 32]，其中最后 32 个通道为 30 个观测量和 2 个位移图。")

        x_tensor = torch.from_numpy(x_data).float()
        if x_tensor.max() > 1.5:
            x_tensor = x_tensor / 255.0

        self.measurements = x_tensor[..., :30].permute(0, 3, 1, 2).contiguous()
        self.shift_x = x_tensor[..., 30].unsqueeze(1).contiguous() * shift_scale
        self.shift_y = x_tensor[..., 31].unsqueeze(1).contiguous() * shift_scale
        self.net_input = x_tensor.view(x_tensor.shape[0], -1)

        self.targets = None
        if y_data is not None:
            y_tensor = torch.from_numpy(y_data).float()
            if y_tensor.ndim == 4 and y_tensor.shape[-1] == 1:
                y_tensor = y_tensor.permute(0, 3, 1, 2)
            elif y_tensor.ndim == 3:
                y_tensor = y_tensor.unsqueeze(1)

            if y_tensor.max() > 1.5:
                y_tensor = y_tensor / 255.0

            self.targets = y_tensor.contiguous()

    def __len__(self):
        return self.net_input.shape[0]

    def __getitem__(self, idx):
        sample = {
            "net_input": self.net_input[idx],
            "measurements": self.measurements[idx],
            "shift_x": self.shift_x[idx],
            "shift_y": self.shift_y[idx],
        }
        if self.targets is not None:
            sample["target"] = self.targets[idx]
        return sample


def build_mirror_hadamard_masks(grid_size=32):
    """
    根据 data_generate_test.py 生成 15 组镜像 Hadamard 正负掩膜。
    返回:
        pos_masks, neg_masks: [15, grid_size, grid_size]
    """

    if grid_size % 8 != 0:
        raise ValueError("grid_size 必须能被 8 整除。")

    pattern_matrix = hadamard(16)
    pattern_pos = (pattern_matrix + 1.0) / 2.0
    pattern_neg = -(pattern_matrix - 1.0) / 2.0

    repeat_num = grid_size // 8
    pos_masks = []
    neg_masks = []

    for i in range(1, 16):
        pos_unit = pattern_pos[i].reshape(4, 4).T
        neg_unit = pattern_neg[i].reshape(4, 4).T

        pos_block = np.hstack([pos_unit, np.fliplr(pos_unit)])
        pos_block = np.vstack([pos_block, np.flipud(pos_block)])

        neg_block = np.hstack([neg_unit, np.fliplr(neg_unit)])
        neg_block = np.vstack([neg_block, np.flipud(neg_block)])

        pos_masks.append(np.tile(pos_block, (repeat_num, repeat_num)))
        neg_masks.append(np.tile(neg_block, (repeat_num, repeat_num)))

    pos_masks = torch.from_numpy(np.stack(pos_masks)).float()
    neg_masks = torch.from_numpy(np.stack(neg_masks)).float()
    return pos_masks, neg_masks


class ShiftAwareForwardModel(nn.Module):
    """
    将 SPINet 的重建图重新投影到 30 个观测通道上。
    前向过程对齐 data_generate1.py:
    1. 重建图 10 倍最近邻上采样
    2. 掩膜 10 倍最近邻上采样
    3. 使用输入偏移矩阵做离散偏移
    4. 先调制，再做高斯串扰和仿射变换
    5. 最后块平均下采样到 32x32
    """

    def __init__(
        self,
        image_size=64,
        measurement_size=16,
        oversample_factor=10,
        gaussian_kernel_size=31,
        gaussian_sigma=7.0,
        affine_theta_deg=0.05,
        affine_scale=1.002,
    ):
        super().__init__()
        self.image_size = image_size
        self.measurement_size = measurement_size
        self.oversample_factor = oversample_factor
        self.highres_size = image_size * oversample_factor
        self.block_size = self.highres_size // measurement_size
        self.affine_theta_deg = affine_theta_deg
        self.affine_scale = affine_scale

        pos_masks, neg_masks = build_mirror_hadamard_masks(image_size)
        pos_masks_highres = F.interpolate(
            pos_masks.unsqueeze(1),
            scale_factor=oversample_factor,
            mode="nearest",
        )
        neg_masks_highres = F.interpolate(
            neg_masks.unsqueeze(1),
            scale_factor=oversample_factor,
            mode="nearest",
        )
        self.register_buffer("pos_masks_highres", pos_masks_highres)
        self.register_buffer("neg_masks_highres", neg_masks_highres)

        gaussian_1d = torch.arange(gaussian_kernel_size, dtype=torch.float32) - (gaussian_kernel_size - 1) / 2
        gaussian_1d = torch.exp(-(gaussian_1d ** 2) / (2 * gaussian_sigma ** 2))
        gaussian_1d = gaussian_1d / gaussian_1d.sum()
        gaussian_2d = torch.outer(gaussian_1d, gaussian_1d)
        self.register_buffer("gaussian_kernel", gaussian_2d.unsqueeze(0).unsqueeze(0))

    def _expand_shift_field(self, shift):
        return F.interpolate(
            shift,
            size=(self.highres_size, self.highres_size),
            mode="nearest",
        )

    def _discrete_shift_masks(self, masks, shift_x, shift_y):
        batch_size = shift_x.shape[0]
        mask_count = masks.shape[0]
        height = masks.shape[-2]
        width = masks.shape[-1]

        base_masks = masks.unsqueeze(0).expand(batch_size, -1, -1, -1)
        base_masks = base_masks.reshape(batch_size * mask_count, 1, height, width)

        global_shift_x = torch.round(shift_x.mean(dim=(1, 2, 3), keepdim=True)).to(torch.long)
        global_shift_y = torch.round(shift_y.mean(dim=(1, 2, 3), keepdim=True)).to(torch.long)
        shift_x = global_shift_x.expand(-1, 1, height, width).repeat_interleave(mask_count, dim=0)
        shift_y = global_shift_y.expand(-1, 1, height, width).repeat_interleave(mask_count, dim=0)

        y_coords = torch.arange(height, device=base_masks.device, dtype=torch.long).view(1, height, 1)
        x_coords = torch.arange(width, device=base_masks.device, dtype=torch.long).view(1, 1, width)
        src_y = torch.remainder(y_coords - shift_y.squeeze(1), height)
        src_x = torch.remainder(x_coords - shift_x.squeeze(1), width)

        flat_indices = (src_y * width + src_x).view(batch_size * mask_count, 1, height * width)
        shifted_masks = torch.gather(base_masks.view(batch_size * mask_count, 1, height * width), 2, flat_indices)
        return shifted_masks.view(batch_size, mask_count, height, width)

    def _apply_crosstalk(self, images):
        padding = self.gaussian_kernel.shape[-1] // 2
        padded = F.pad(images, (padding, padding, padding, padding), mode="reflect")
        return F.conv2d(padded, self.gaussian_kernel.expand(images.shape[1], -1, -1, -1), groups=images.shape[1])

    def _apply_affine_transform(self, images):
        batch_size, channels, height, width = images.shape
        theta_rad = np.deg2rad(self.affine_theta_deg)
        cos_theta = self.affine_scale * np.cos(theta_rad)
        sin_theta = self.affine_scale * np.sin(theta_rad)

        affine = torch.tensor(
            [[cos_theta, -sin_theta, 0.0], [sin_theta, cos_theta, 0.0]],
            dtype=images.dtype,
            device=images.device,
        ).unsqueeze(0).expand(batch_size, -1, -1)
        grid = F.affine_grid(affine, images.size(), align_corners=False)
        return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def forward(self, reconstruction, shift_x, shift_y):
        if reconstruction.shape[-1] != self.image_size:
            reconstruction = F.interpolate(
                reconstruction,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )

        highres_image = F.interpolate(
            reconstruction,
            size=(self.highres_size, self.highres_size),
            mode="nearest",
        )
        pos_masks = self._discrete_shift_masks(self.pos_masks_highres.squeeze(1), shift_x, shift_y)
        neg_masks = self._discrete_shift_masks(self.neg_masks_highres.squeeze(1), shift_x, shift_y)

        pos_measurements = highres_image * pos_masks
        neg_measurements = highres_image * neg_masks

        pos_measurements = self._apply_crosstalk(pos_measurements)
        neg_measurements = self._apply_crosstalk(neg_measurements)

        pos_measurements = self._apply_affine_transform(pos_measurements)
        neg_measurements = self._apply_affine_transform(neg_measurements)

        pos_measurements = F.avg_pool2d(pos_measurements, kernel_size=self.block_size, stride=self.block_size)
        neg_measurements = F.avg_pool2d(neg_measurements, kernel_size=self.block_size, stride=self.block_size)
        return torch.cat([pos_measurements, neg_measurements], dim=1)


class TotalVariationLoss(nn.Module):
    def forward(self, x):
        loss_h = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
        loss_w = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
        return loss_h + loss_w


class UnsupervisedSPINetStage(nn.Module):
    """
    非监督阶段整体框架:
    1. 用监督阶段 SPINet 从 32 通道输入重建高分辨率图像
    2. 用位移图和 Hadamard 镜像掩膜做前向投影
    3. 通过观测一致性损失更新网络
    """

    def __init__(self, num_measurements, img_size=128, base_channels=64, measurement_size=32):
        super().__init__()
        self.reconstruction_net = SPINet(
            num_measurements=num_measurements,
            img_size=img_size,
            base_channels=base_channels,
        )
        self.forward_model = ShiftAwareForwardModel(
            image_size=img_size,
            measurement_size=measurement_size,
        )

    def forward(self, net_input, shift_x, shift_y):
        reconstruction = self.reconstruction_net(net_input)
        simulated_measurements = self.forward_model(reconstruction, shift_x, shift_y)
        return reconstruction, simulated_measurements


@dataclass
class TestTimeAdaptationConfig:
    lr: float = 1e-7
    iterations: int = 50
    lambda_tv: float = 0.05
    shift_scale: float = 10.0
    output_dir: str = ""
    supervised_ckpt: str = ""
    save_checkpoint: bool = True
    save_visualization_png: bool = True


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_run_logging(log_dir, log_name="train.log"):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_name)
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)
    print(f"Logging to: {log_path}")
    return log_file


def load_supervised_weights(model, checkpoint_path, device):
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.reconstruction_net.load_state_dict(state_dict, strict=False)
        print(f"Loaded supervised checkpoint: {checkpoint_path}")
    else:
        print("Supervised checkpoint not found, unsupervised stage will start from random initialization.")


def infer_image_size_from_target(y_data):
    if y_data is None:
        return 128
    if y_data.ndim == 3:
        return y_data.shape[-1]
    if y_data.ndim == 4:
        return y_data.shape[1] if y_data.shape[1] != 1 else y_data.shape[-1]
    raise ValueError("Unsupported y_data shape.")


def build_unsupervised_model_from_data(x_data, y_data=None, config=None, device=None):
    if config is None:
        config = TestTimeAdaptationConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = UnsupervisedSPIDataset(x_data, y_data=y_data, shift_scale=config.shift_scale)
    print("\n--- Unsupervised Data Shapes ---")
    print(f"x_data shape: {x_data.shape}")
    print(f"measurements shape: {dataset.measurements.shape}")
    print(f"shift_x shape: {dataset.shift_x.shape}")
    print(f"shift_y shape: {dataset.shift_y.shape}")
    print(f"net_input shape: {dataset.net_input.shape}")
    if dataset.targets is not None:
        print(f"target shape: {dataset.targets.shape}")

    num_measurements = dataset[0]["net_input"].numel()
    img_size = infer_image_size_from_target(y_data)
    measurement_size = dataset[0]["measurements"].shape[-1]

    model = UnsupervisedSPINetStage(
        num_measurements=num_measurements,
        img_size=img_size,
        measurement_size=measurement_size,
    ).to(device)
    load_supervised_weights(model, config.supervised_ckpt, device)
    return model, dataset


def prepare_single_sample(sample, device):
    prepared = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            prepared[key] = value.unsqueeze(0).to(device)
        else:
            prepared[key] = value
    return prepared


def compute_image_ssim(target, reconstruction):
    target_np = target.squeeze().detach().cpu().numpy()
    reconstruction_np = reconstruction.squeeze().detach().cpu().numpy()

    target_np = np.clip(target_np, 0.0, 1.0)
    reconstruction_np = np.clip(reconstruction_np, 0.0, 1.0)

    return structural_similarity(target_np, reconstruction_np, data_range=1.0)


def evaluate_single_sample(model, sample, device):
    measurement_criterion = nn.MSELoss().to(device)
    tv_criterion = TotalVariationLoss().to(device)

    model.eval()
    sample = prepare_single_sample(sample, device)
    with torch.no_grad():
        reconstruction, simulated_measurements = model(
            sample["net_input"], sample["shift_x"], sample["shift_y"]
        )
        print(f"reconstruction shape: {tuple(reconstruction.shape)}")
        print(f"simulated_measurements shape: {tuple(simulated_measurements.shape)}")
        mse_loss = measurement_criterion(simulated_measurements, sample["measurements"])
        tv_loss = tv_criterion(reconstruction)
        psnr = None
        ssim = None
        if "target" in sample:
            psnr = compute_batch_psnr(sample["target"], torch.clamp(reconstruction, 0, 1))
            ssim = compute_image_ssim(sample["target"], reconstruction)

    return {
        "reconstruction": reconstruction.detach().cpu(),
        "simulated_measurements": simulated_measurements.detach().cpu(),
        "measurement_mse": mse_loss.item(),
        "tv_loss": tv_loss.item(),
        "image_psnr": psnr,
        "image_ssim": ssim,
    }


def fine_tune_single_sample(model, sample, config=None, device=None, verbose=True):
    """
    论文中的无监督阶段:
    1. 用监督阶段参数初始化
    2. 针对当前单个测试样本做快速微调
    3. 损失为 measurement-domain MSE + lambda * TV
    """
    if config is None:
        config = TestTimeAdaptationConfig()
    if device is None:
        device = next(model.parameters()).device

    sample = prepare_single_sample(sample, device)
    measurement_criterion = nn.MSELoss().to(device)
    tv_criterion = TotalVariationLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr)

    history = []
    best_state = None
    best_loss = float("inf")
    best_reconstruction = None
    best_image_psnr = float("-inf")
    best_image_psnr_iteration = None
    best_image_ssim = None

    model.train()
    for step in range(config.iterations):
        optimizer.zero_grad()
        reconstruction, simulated_measurements = model(
            sample["net_input"], sample["shift_x"], sample["shift_y"]
        )

        mse_loss = measurement_criterion(simulated_measurements, sample["measurements"])
        tv_loss = tv_criterion(reconstruction)
        total_loss = mse_loss + config.lambda_tv * tv_loss

        total_loss.backward()
        optimizer.step()

        psnr = None
        ssim = None
        if "target" in sample:
            with torch.no_grad():
                psnr = compute_batch_psnr(sample["target"], torch.clamp(reconstruction, 0, 1))
                ssim = compute_image_ssim(sample["target"], reconstruction)

        record = {
            "iteration": step + 1,
            "total_loss": total_loss.item(),
            "measurement_mse": mse_loss.item(),
            "tv_loss": tv_loss.item(),
            "image_psnr": psnr,
            "image_ssim": ssim,
        }
        history.append(record)

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_reconstruction = reconstruction.detach().cpu().clone()

        if psnr is not None and psnr > best_image_psnr:
            best_image_psnr = psnr
            best_image_psnr_iteration = step + 1
            best_image_ssim = ssim

        if verbose:
            msg = (
                f"Iter {step + 1:03d}/{config.iterations} | "
                f"Loss: {total_loss.item():.8f} | "
                f"Measurement MSE: {mse_loss.item():.8f} | "
                f"TV: {tv_loss.item():.8f}"
            )
            if psnr is not None:
                msg += f" | Image PSNR: {psnr:.2f} dB | Image SSIM: {ssim:.4f}"
            print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)

    if verbose and best_image_psnr_iteration is not None:
        print(
            f"Debug Best Image PSNR Iteration: {best_image_psnr_iteration} | "
            f"Image PSNR: {best_image_psnr:.2f} dB | "
            f"Image SSIM: {best_image_ssim:.4f}"
        )

    if config.save_checkpoint:
        os.makedirs(config.output_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(config.output_dir, "spinet_unsupervised_best_single.pth"))

    return {
        "model": model,
        "best_reconstruction": best_reconstruction,
        "history": history,
        "best_loss": best_loss,
        "best_image_psnr": best_image_psnr if best_image_psnr_iteration is not None else None,
        "best_image_psnr_iteration": best_image_psnr_iteration,
    }


def fine_tune_test_sample(x_data, sample_index=0, y_data=None, config=None, device=None, verbose=True):
    """
    便捷入口:
    - 用监督阶段权重初始化 SPINet
    - 从 x_data 中取一个测试样本
    - 对该样本执行 test-time unsupervised adaptation
    """
    if config is None:
        config = TestTimeAdaptationConfig()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, dataset = build_unsupervised_model_from_data(x_data, y_data=y_data, config=config, device=device)
    sample = dataset[sample_index]
    before = evaluate_single_sample(model, sample, device)
    result = fine_tune_single_sample(model, sample, config=config, device=device, verbose=verbose)
    after = evaluate_single_sample(result["model"], sample, device)

    return {
        "sample_index": sample_index,
        "before": before,
        "after": after,
        "history": result["history"],
        "best_reconstruction": result["best_reconstruction"],
        "model": result["model"],
    }


def save_reconstruction_outputs(result, sample, config):
    os.makedirs(config.output_dir, exist_ok=True)
    sample_index = result["sample_index"]

    before_reconstruction = result["before"]["reconstruction"].squeeze().numpy()
    after_reconstruction = result["after"]["reconstruction"].squeeze().numpy()
    before_error = None
    after_error = None
    target = None

    if "target" in sample:
        target = sample["target"].squeeze().cpu().numpy()
        before_error = np.abs(before_reconstruction - target)
        after_error = np.abs(after_reconstruction - target)

    if config.save_visualization_png:
        plt.imsave(
            os.path.join(config.output_dir, f"sample_{sample_index:04d}_before.png"),
            before_reconstruction,
            cmap="gray",
        )
        plt.imsave(
            os.path.join(config.output_dir, f"sample_{sample_index:04d}_after.png"),
            after_reconstruction,
            cmap="gray",
        )

        if target is not None:
            vmax = max(before_error.max(), after_error.max(), 1e-8)

            plt.imsave(
                os.path.join(config.output_dir, f"sample_{sample_index:04d}_ground_truth.png"),
                target,
                cmap="gray",
            )

            plt.imsave(
                os.path.join(config.output_dir, f"sample_{sample_index:04d}_before_error.png"),
                before_error,
                cmap="jet",
                vmin=0.0,
                vmax=vmax,
            )
            plt.imsave(
                os.path.join(config.output_dir, f"sample_{sample_index:04d}_after_error.png"),
                after_error,
                cmap="jet",
                vmin=0.0,
                vmax=vmax,
            )

            plt.figure(figsize=(20, 4))

            title_before = "Before"
            title_after = "After"
            if result["before"]["image_psnr"] is not None:
                title_before += (
                    f"\nPSNR: {result['before']['image_psnr']:.2f} dB"
                    f", SSIM: {result['before']['image_ssim']:.4f}"
                )
                title_after += (
                    f"\nPSNR: {result['after']['image_psnr']:.2f} dB"
                    f", SSIM: {result['after']['image_ssim']:.4f}"
                )

            plt.subplot(1, 5, 1)
            plt.imshow(before_reconstruction, cmap="gray")
            plt.title(title_before)
            plt.axis("off")

            plt.subplot(1, 5, 2)
            plt.imshow(after_reconstruction, cmap="gray")
            plt.title(title_after)
            plt.axis("off")

            plt.subplot(1, 5, 3)
            plt.imshow(target, cmap="gray")
            plt.title("Ground Truth")
            plt.axis("off")

            plt.subplot(1, 5, 4)
            plt.imshow(before_error, cmap="jet", vmin=0.0, vmax=vmax)
            plt.title("Before Error")
            plt.axis("off")

            plt.subplot(1, 5, 5)
            plt.imshow(after_error, cmap="jet", vmin=0.0, vmax=vmax)
            plt.title("After Error")
            plt.axis("off")

            plt.tight_layout()
            plt.savefig(
                os.path.join(config.output_dir, f"sample_{sample_index:04d}_comparison.png"),
                dpi=200,
                bbox_inches="tight",
            )
            plt.close()


def main():
    INPUT_RUN_NAME = "0412-15"
    OUTPUT_RUN_NAME = "0412-04"
    supervised_run_dir = os.path.join("/root/SPINet/SPInet/output", INPUT_RUN_NAME)
    unsupervised_run_dir = os.path.join("/root/SPINet/SPInet/output_unsupervised", OUTPUT_RUN_NAME)
    setup_run_logging(unsupervised_run_dir)

    x_path = os.path.join(supervised_run_dir, "splits", "XTrain_Un.npy")
    y_path = os.path.join(supervised_run_dir, "splits", "YTrain_Un.npy")

    if not os.path.exists(x_path):
        print(f"Cannot find input data: {x_path}")
        return

    x_data = np.load(x_path)
    y_data = np.load(y_path) if os.path.exists(y_path) else None

    config = TestTimeAdaptationConfig(
        output_dir=unsupervised_run_dir,
        supervised_ckpt=os.path.join(supervised_run_dir, "best_model", "spinet_best.pth"),
    )
    dataset = UnsupervisedSPIDataset(x_data, y_data=y_data, shift_scale=config.shift_scale)
    num_samples = min(3, len(dataset))

    for sample_index in range(num_samples):
        print(f"\n===== Sample {sample_index} =====")
        result = fine_tune_test_sample(x_data, sample_index=sample_index, y_data=y_data, config=config, verbose=True)
        save_reconstruction_outputs(result, dataset[sample_index], config)

        print("\nSingle-sample test-time adaptation finished.")
        print(f"Before adaptation Measurement MSE: {result['before']['measurement_mse']:.8f}")
        print(f"After adaptation Measurement MSE:  {result['after']['measurement_mse']:.8f}")
        if result["after"]["image_psnr"] is not None:
            print(f"Before adaptation Image PSNR: {result['before']['image_psnr']:.2f} dB")
            print(f"After adaptation Image PSNR:  {result['after']['image_psnr']:.2f} dB")
            print(f"Before adaptation Image SSIM: {result['before']['image_ssim']:.4f}")
            print(f"After adaptation Image SSIM:  {result['after']['image_ssim']:.4f}")

    print(f"Outputs saved to: {os.path.abspath(config.output_dir)}")

    # new
    print("\n" + "=" * 60)
    print("DEBUG: Data Shape Analysis")
    print("=" * 60)

    sample = dataset[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n1. Input shapes:")
    print(f"   net_input: {sample['net_input'].shape}")
    print(f"   measurements: {sample['measurements'].shape}")
    print(f"   shift_x: {sample['shift_x'].shape}")
    print(f"   target: {sample['target'].shape}")

    print(f"\n2. Shift statistics:")
    print(f"   shift_x range: [{sample['shift_x'].min():.2f}, {sample['shift_x'].max():.2f}]")
    print(f"   shift_x mean: {sample['shift_x'].mean():.2f}")
    print(f"   shift_x std: {sample['shift_x'].std():.2f}")
    print(f"   shift_x unique count: {len(torch.unique(sample['shift_x']))}")

    print(f"\n3. Forward model test:")
    model, _ = build_unsupervised_model_from_data(x_data, y_data, config, device)
    sample_gpu = prepare_single_sample(sample, device)

    with torch.no_grad():
        reconstruction, simulated = model(
            sample_gpu['net_input'],
            sample_gpu['shift_x'],
            sample_gpu['shift_y']
        )

    print(f"   reconstruction: {reconstruction.shape}")
    print(f"   simulated: {simulated.shape}")
    print(f"   measurements: {sample_gpu['measurements'].shape}")

    print(f"\n4. Shape compatibility check:")
    if simulated.shape == sample_gpu['measurements'].shape:
        print(f"   ✅ Shapes match!")
    else:
        print(f"   ❌ Shape mismatch!")
        print(f"      Expected: {sample_gpu['measurements'].shape}")
        print(f"      Got: {simulated.shape}")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
