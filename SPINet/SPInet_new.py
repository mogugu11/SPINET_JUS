import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import numpy as np
import os
import matplotlib.pyplot as plt

# ==========================================
# 1. SPINet 模型定义
# ==========================================

class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))

class GCBlock(nn.Module):
    def __init__(self, in_channels, ratio=4):
        super(GCBlock, self).__init__()
        mid_channels = max(in_channels // ratio, 16)
        self.conv_mask = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.channel_add_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1),
            nn.LayerNorm([mid_channels, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=1)
        )

    def forward(self, x):
        b, c, h, w = x.size()
        x_reshape = x.view(b, c, h * w)
        mask = self.conv_mask(x).view(b, 1, h * w)
        mask = F.softmax(mask, dim=2)
        context = torch.bmm(x_reshape, mask.permute(0, 2, 1)).unsqueeze(3)
        return x + self.channel_add_conv(context)

class RCABlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(RCABlock, self).__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        body_feat = self.body(x)
        attn = self.channel_attention(self.avg_pool(body_feat))
        return x + body_feat * attn

class SPINet(nn.Module):
    def __init__(self, num_measurements, img_size=128, base_channels=64):
        super(SPINet, self).__init__()
        '''
        # 输入为1-D形式
        self.img_size = img_size
        self.base_channels = base_channels
        
        # Input Layer
        self.fc = nn.Linear(num_measurements, base_channels * img_size * img_size)
        self.init_conv = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        self.pre_res_blocks = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(4)])
        '''

        # 输入为 N*16*16*32
        self.img_size = img_size
        self.base_channels = base_channels
        
        # --- FC 输出尺寸变为4  ---
        # 现在是: 4 * img_size * img_size (映射到 4 个特征平面)
        self.fc = nn.Linear(num_measurements, 4 * img_size * img_size) 
        self.init_conv = nn.Conv2d(4, base_channels, kernel_size=3, padding=1)
        self.pre_res_blocks = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(4)])

        # Encoder
        self.sconv1 = nn.Conv2d(base_channels, base_channels*2, kernel_size=3, stride=2, padding=1)
        self.gc1 = GCBlock(base_channels*2)
        
        self.sconv2 = nn.Conv2d(base_channels*2, base_channels*4, kernel_size=3, stride=2, padding=1)
        self.gc2 = GCBlock(base_channels*4)
        
        self.sconv3 = nn.Conv2d(base_channels*4, base_channels*8, kernel_size=3, stride=2, padding=1)
        self.gc3 = GCBlock(base_channels*8)

        # Skips (RCA)
        self.skip1_rca = nn.Sequential(*[RCABlock(base_channels) for _ in range(4)])
        self.skip2_rca = nn.Sequential(*[RCABlock(base_channels*2) for _ in range(3)])
        self.skip3_rca = nn.Sequential(*[RCABlock(base_channels*4) for _ in range(2)])
        self.bottleneck_rca = RCABlock(base_channels*8)

        # Decoder
        self.tconv1 = nn.ConvTranspose2d(base_channels*8, base_channels*4, kernel_size=4, stride=2, padding=1)
        self.fusion1 = nn.Conv2d(base_channels*8, base_channels*4, kernel_size=3, padding=1)

        self.tconv2 = nn.ConvTranspose2d(base_channels*4, base_channels*2, kernel_size=4, stride=2, padding=1)
        self.fusion2 = nn.Conv2d(base_channels*4, base_channels*2, kernel_size=3, padding=1)

        self.tconv3 = nn.ConvTranspose2d(base_channels*2, base_channels, kernel_size=4, stride=2, padding=1)
        self.fusion3 = nn.Conv2d(base_channels*2, base_channels, kernel_size=3, padding=1)

        # Output Layer
        self.post_res_blocks = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(4)])
        self.tail_conv = nn.Conv2d(base_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.fc(x)
        '''
        x = x.view(-1, self.base_channels, self.img_size, self.img_size)
        x = self.init_conv(x)
        '''
        # 输入为 N*16*16*32，Reshape 为 4 通道
        x = x.view(-1, 4, self.img_size, self.img_size) 
        
        x = self.init_conv(x)
        
        f1 = self.pre_res_blocks(x) 
        
        f2 = self.gc1(self.sconv1(f1))
        f3 = self.gc2(self.sconv2(f2))
        f4 = self.gc3(self.sconv3(f3))
        
        f1_skip = self.skip1_rca(f1)
        f2_skip = self.skip2_rca(f2)
        f3_skip = self.skip3_rca(f3)
        f4_proc = self.bottleneck_rca(f4)
        
        up3 = self.tconv1(f4_proc)
        out3 = self.fusion1(torch.cat([up3, f3_skip], dim=1))
        
        up2 = self.tconv2(out3)
        out2 = self.fusion2(torch.cat([up2, f2_skip], dim=1))
        
        up1 = self.tconv3(out2)
        out1 = self.fusion3(torch.cat([up1, f1_skip], dim=1))
        
        return self.tail_conv(self.post_res_blocks(out1))

# ==========================================
# 2. 数据集加载器 (读取 .npy)
# ==========================================

class SPI_Dataset(Dataset):
    def __init__(self, x_data, y_data):
        print("\n--- Processing Data Shapes ---")
        print(f"Raw X shape: {x_data.shape}")
        print(f"Raw Y shape: {y_data.shape}")

        # 1. 处理 X: 强制拉平
        # 无论输入是 [N, 16, 16, 32] 还是 [N, 8192]，都变为 [N, 8192]
        self.x_data = torch.from_numpy(x_data).float()
        self.x_data = self.x_data.view(self.x_data.shape[0], -1)
        print(f"Processed X shape (Input to net): {self.x_data.shape}")
        
        # 2. 处理 Y: 自动纠正维度顺序
        # 目标格式: [N, 1, H, W]
        y_tensor = torch.from_numpy(y_data).float()
        
        # Case A: [N, H, W, 1] -> 转换为 [N, 1, H, W]
        if y_tensor.ndim == 4 and y_tensor.shape[-1] == 1:
            print("Detected Channel-Last format (N,H,W,1), converting to (N,1,H,W)...")
            y_tensor = y_tensor.permute(0, 3, 1, 2)
            
        # Case B: [N, H, W] -> 增加通道维 -> [N, 1, H, W]
        elif y_tensor.ndim == 3:
            print("Detected No-Channel format (N,H,W), adding channel dim...")
            y_tensor = y_tensor.unsqueeze(1)
            
        # 归一化
        if y_tensor.max() > 1.0:
            y_tensor = y_tensor / 255.0
            
        self.y_data = y_tensor
        print(f"Processed Y shape (Target): {self.y_data.shape}")
        
        # 最终检查
        if self.y_data.shape[1] != 1:
            print("Warning: Y data has >1 channels. Converting to Grayscale mean.")
            self.y_data = torch.mean(self.y_data, dim=1, keepdim=True)

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]

# ==========================================
# 3. 损失函数与工具
# ==========================================

class CharbonnierLoss(nn.Module):
    """
    损失函数CharbonnierLoss实现
    """
    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        loss = torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))
        return loss

def calculate_psnr(img1, img2):
    """
    单张图片psnr计算
    """
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0: return 100
    return 10 * torch.log10(1 / mse)

def compute_batch_psnr(img1, img2):
    """
    计算一个 Batch 的平均 PSNR
    img1, img2: [B, C, H, W]
    """
    with torch.no_grad():
        # 自动判断数据范围 (1.0 还是 255.0)
        if img1.max() > 2.0: 
            data_range = 255.0
        else:
            data_range = 1.0
            
        mse = torch.mean((img1 - img2) ** 2, dim=[1, 2, 3])
        # 防止 mse 为 0
        mse = torch.clamp(mse, min=1e-10)
        psnr = 10 * torch.log10((data_range ** 2) / mse)
        return torch.mean(psnr).item()

def save_visualization_plot(model, loader, device, save_path="training_result.png"):
    """
    训练结束后，自动保存对比图
    """
    model.eval()
    print(f"\nGeneratin visualization to {save_path}...")
    
    # 获取一个 Batch
    x_batch, y_batch = next(iter(loader))
    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device)
    
    with torch.no_grad():
        preds = model(x_batch)
    
    # 限制范围并转 CPU
    if y_batch.max() <= 1.0:
        preds = torch.clamp(preds, 0, 1)
        data_range = 1.0
    else:
        preds = torch.clamp(preds, 0, 255)
        data_range = 255.0
        
    y_batch = y_batch.cpu().numpy()
    preds = preds.cpu().numpy()
    
    # 绘图 (取前 4 张)
    num_imgs = min(4, len(y_batch))
    plt.figure(figsize=(12, 4 * num_imgs))
    
    for i in range(num_imgs):
        gt = y_batch[i].squeeze()
        pred = preds[i].squeeze()
        
        # PSNR 计算
        mse = np.mean((gt - pred)**2)
        psnr = 10 * np.log10(data_range**2 / mse) if mse > 0 else 100
        
        # Ground Truth
        plt.subplot(num_imgs, 3, i*3 + 1)
        plt.imshow(gt, cmap='gray')
        plt.title("Ground Truth")
        plt.axis('off')
        
        # Reconstruction
        plt.subplot(num_imgs, 3, i*3 + 2)
        plt.imshow(pred, cmap='gray')
        plt.title(f"Reconstruction\nPSNR: {psnr:.2f} dB")
        plt.axis('off')
        
        # Error Map
        plt.subplot(num_imgs, 3, i*3 + 3)
        plt.imshow(np.abs(gt - pred), cmap='jet')
        plt.title("Error Map")
        plt.colorbar()
        plt.axis('off')
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print("Done.")

# ==========================================
# 【新增】训练过程可视化函数
# ==========================================

def plot_training_history(history, save_dir="training"):
    """
    绘制训练过程曲线图并保存到指定文件夹
    
    Args:
        history: 包含训练记录的字典
        save_dir: 保存目录
    """
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # ===== 图1: Loss曲线 =====
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_curve.png'), dpi=150)
    plt.close()
    print(f"Saved: {save_dir}/loss_curve.png")
    
    # ===== 图2: PSNR曲线 =====
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['val_psnr'], 'g-', label='Val PSNR', linewidth=2)
    
    # 标注最佳点
    best_epoch = np.argmax(history['val_psnr']) + 1
    best_psnr = max(history['val_psnr'])
    plt.scatter([best_epoch], [best_psnr], color='red', s=100, zorder=5, label=f'Best: {best_psnr:.2f} dB @ Epoch {best_epoch}')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('PSNR (dB)', fontsize=12)
    plt.title('Validation PSNR', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'psnr_curve.png'), dpi=150)
    plt.close()
    print(f"Saved: {save_dir}/psnr_curve.png")
    
    # ===== 图3: 综合图 (Loss + PSNR) =====
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图: Loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Curves', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 右图: PSNR
    ax2.plot(epochs, history['val_psnr'], 'g-', label='Val PSNR', linewidth=2)
    ax2.scatter([best_epoch], [best_psnr], color='red', s=100, zorder=5)
    ax2.annotate(f'Best: {best_psnr:.2f} dB', 
                 xy=(best_epoch, best_psnr), 
                 xytext=(best_epoch + len(epochs)*0.1, best_psnr - 0.5),
                 fontsize=10, color='red',
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('PSNR (dB)', fontsize=12)
    ax2.set_title('PSNR Curve', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_summary.png'), dpi=150)
    plt.close()
    print(f"Saved: {save_dir}/training_summary.png")
    
    # ===== 图4: 学习率曲线 (如果有记录) =====
    if 'lr' in history and len(history['lr']) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history['lr'], 'm-', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.title('Learning Rate Schedule', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.yscale('log')  # 对数坐标更直观
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'lr_curve.png'), dpi=150)
        plt.close()
        print(f"Saved: {save_dir}/lr_curve.png")
    
    # ===== 保存训练数据到CSV =====
    import csv
    csv_path = os.path.join(save_dir, 'training_log.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        if 'lr' in history:
            writer.writerow(['Epoch', 'Train_Loss', 'Val_Loss', 'Val_PSNR', 'LR'])
            for i in range(len(history['train_loss'])):
                writer.writerow([i+1, 
                                 f"{history['train_loss'][i]:.6f}",
                                 f"{history['val_loss'][i]:.6f}",
                                 f"{history['val_psnr'][i]:.4f}",
                                 f"{history['lr'][i]:.8f}"])
        else:
            writer.writerow(['Epoch', 'Train_Loss', 'Val_Loss', 'Val_PSNR'])
            for i in range(len(history['train_loss'])):
                writer.writerow([i+1, 
                                 f"{history['train_loss'][i]:.6f}",
                                 f"{history['val_loss'][i]:.6f}",
                                 f"{history['val_psnr'][i]:.4f}"])
    print(f"Saved: {csv_path}")
    
    print(f"\n✅ All training plots saved to '{save_dir}/' folder")

# ==========================================
# 4. 主训练代码
# ==========================================

def main():
    # --- 配置 ---
    GENERATE_DUMMY = False 
    BATCH_SIZE = 32
    EPOCHS = 50
    LR = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {DEVICE}")
    # 早停参数
    EARLY_STOP_PATIENCE = 30   # 连续多少个 epoch PSNR 不提升就停止
    MIN_DELTA = 0.0 
    
    # --- 数据加载 ---
    if GENERATE_DUMMY:
        print("Creating dummy data...")
        X_all = np.random.randn(100, 16, 16, 32).astype(np.float32)
        # 模拟可能出错的形状 (N, H, W, 1)
        Y_all = np.random.randint(0, 255, (100, 64, 64, 1)).astype(np.float32)
    else:
        if not os.path.exists("XTrain.npy"):
            print("Error: XTrain.npy not found.")
            return
        print("Loading real data...")
        X_all = np.load("XTrain.npy") 
        Y_all = np.load("YTrain.npy")

    # 使用增强版 Dataset
    dataset = SPI_Dataset(X_all, Y_all)
    
    # 自动获取正确的维度
    input_dim = dataset[0][0].shape[0]  # 现在一定是 8192
    
    # 自动获取正确的图像大小 (取倒数第一维 H 或 W，因为已经是 [1, H, W])
    img_size = dataset[0][1].shape[-1]  # 现在一定是 64
    
    print(f"\nFinal Network Config:")
    print(f" > Input Dimension (Vector): {input_dim}")
    print(f" > Output Image Size: {img_size}x{img_size}")
    print(f" > Init Channels: 4")

    # 划分数据
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- 模型构建 ---
    # 修复 NameError: 这里统一使用 input_dim
    model = SPINet(num_measurements=input_dim, img_size=img_size).to(DEVICE)

    # 损失函数与优化器选择
    # 选项1：L1损失
    # criterion = nn.L1Loss().to(DEVICE)
    
    # 选项2：MSE损失
    criterion = nn.MSELoss().to(DEVICE)
    
    # 选项3：Charbonnier损失
    # criterion = CharbonnierLoss(eps=1e-3).to(DEVICE)

    #选项3：PSNR损失
    
    # 选项5：组合损失
    # criterion = CombinedLoss(alpha=0.8, beta=0.2).to(DEVICE)

    # 优化器设置
    optimizer = optim.Adam(model.parameters(), lr=LR)
    '''
    # 添加余弦退火调度器
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=40, T_mult=2, eta_min=1e-6
    )
    '''
    # 【修改】使用普通余弦退火，不重启
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=EPOCHS,      # 整个训练周期
        eta_min=1e-6       # 最小学习率
    )

    # best_psnr初始化
    best_psnr = 0.0

    # 早停计数器
    epochs_no_improve = 0

    # 【新增】训练历史记录
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_psnr': [],
        'lr': []
    }
    
    print("\nStart Training...")
    for epoch in range(EPOCHS):
        model.train()
        loss_val = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            loss_val += loss.item()
        
        # --- 验证循环 (整合 PSNR) ---
        model.eval()
        val_loss = 0
        val_psnr = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(DEVICE), vy.to(DEVICE)
                v_out = model(vx)
                # 确保输出范围合理再计算 loss/psnr
                if vy.max() <= 1.0: v_out = torch.clamp(v_out, 0, 1)
                else: v_out = torch.clamp(v_out, 0, 255)
                
                val_loss += criterion(v_out, vy).item()
                val_psnr += compute_batch_psnr(vy, v_out) # 注意顺序: GT, Pred

        avg_val_loss = val_loss / len(val_loader)
        avg_train_loss = loss_val / len(train_loader)
        avg_val_psnr = val_psnr / len(val_loader)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val PSNR: {avg_val_psnr:.2f} dB")

        # 每个epoch后更新学习率
        scheduler.step()
        
        # 打印当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1} | LR: {current_lr:.6f} | ...")
        
         # 数据记录
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_psnr'].append(avg_val_psnr)
        history['lr'].append(current_lr)       
        # === 基于验证 PSNR 的早停 ===
        if avg_val_psnr > best_psnr + MIN_DELTA:
            # 有提升
            best_psnr = avg_val_psnr
            epochs_no_improve = 0
            torch.save(model.state_dict(), "spinet_best.pth")
        else:
            # 没有提升
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping triggered at epoch {epoch+1}. "
                      f"Best PSNR: {best_psnr:.2f} dB")
                break

    # --- 训练结束：保存结果图 ---
    print(f"\nBest PSNR: {best_psnr:.2f} dB")
    # 绘制并保存训练曲线
    plot_training_history(history, save_dir="/root/my_python/SPInet/training")
    # 加载最好的模型进行绘图
    model.load_state_dict(torch.load("spinet_best.pth"))
    save_visualization_plot(model, val_loader, DEVICE, save_path="/root/my_python/SPInet/training/training_result_mse.png")
    

if __name__ == "__main__":
    main()