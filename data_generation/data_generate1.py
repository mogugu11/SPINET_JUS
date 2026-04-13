import numpy as np
import cupy as cp
from cupyx.scipy.ndimage import convolve as cp_convolve
import cv2
import matplotlib.pyplot as plt
from scipy.linalg import hadamard
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.interpolate import interp2d, griddata
from scipy.signal import convolve2d, medfilt2d
import os
import logging
import sys
from sklearn.linear_model import LinearRegression
import warnings
import glob
import random
from skimage.feature import canny
from skimage.restoration import inpaint
from skimage.morphology import disk, dilation, opening

def setup_logging():
    """设置日志配置"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('/root/SPINet/data_generation/runlog/generate_run1.log', encoding='utf-8'),  # 输出到文件
            logging.StreamHandler(sys.stdout)  # 同时输出到控制台
        ]
    )


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 忽略特定警告
warnings.filterwarnings('ignore', category=RuntimeWarning, message='Mean of empty slice')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value encountered in sqrt')


class HadamardImagingSimulation:
    def __init__(self):
        self.pattern_matrix = None
        self.pattern_matrix_1 = None
        self.pattern_matrix_2 = None
        self.mirror_block_1 = []
        self.mirror_block_2 = []
        self.mirror_pattern_1 = []
        self.mirror_pattern_2 = []
        self.mirror_pattern = []
        self.mirror_pattern_shift_1 = []
        self.mirror_pattern_shift_2 = []
        self.mirror_pattern_shift = []
        self.mirror_pattern_shift_pinv = []
        self.mirror_image_1 = []
        self.mirror_image_2 = []
        self.mirror_image_store = []
        self.mirror_image = []
        self.origin = None
        self.lowres = None
        self.origin_store = None
        self.input_image = None
        self.reconstruction_image = None
        self.reconstruction_image_shift = None
        self.shift_estimate_x = None
        self.shift_estimate_y = None
        self.logger = logging.getLogger(__name__)
    
    def log_info(self, message):
        """记录信息级别日志"""
        self.logger.info(message)
    
    def log_warning(self, message):
        """记录警告级别日志"""
        self.logger.warning(message)
    
    def log_error(self, message):
        """记录错误级别日志"""
        self.logger.error(message)
    
    def sparse_block_mean_downsample(self, M, block_size):
        """
        稀疏块平均下采样函数
        """
        rows, cols = M.shape
        new_rows = rows // block_size
        new_cols = cols // block_size

        # 使用reshape和mean进行高效下采样
        downsampled = M[:new_rows * block_size, :new_cols * block_size].reshape(
            new_rows, block_size, new_cols, block_size).mean(axis=(1, 3))

        return downsampled

    def apply_barrel_distortion(self, img, k1, k2):
        """
        桶形畸变仿真函数
        """
        # 确保图像是浮点类型
        if img.dtype != np.float64:
            img = img.astype(np.float64) / 255.0

        rows, cols = img.shape

        # 坐标网格（以中心为原点）
        X, Y = np.meshgrid(np.arange(cols), np.arange(rows))
        Xc = X - cols / 2
        Yc = Y - rows / 2

        # 桶形畸变映射（正向）
        R2 = Xc ** 2 + Yc ** 2
        R4 = R2 ** 2
        scale = 1 + k1 * R2 + k2 * R4

        Xd = Xc * scale + cols / 2
        Yd = Yc * scale + rows / 2

        # 限制在有效范围内
        Xd = np.clip(Xd, 1, cols - 1)
        Yd = np.clip(Yd, 1, rows - 1)

        # 获取整数和小数部分
        x1 = np.floor(Xd).astype(int)
        y1 = np.floor(Yd).astype(int)
        x2 = x1 + 1
        y2 = y1 + 1
        dx = Xd - x1
        dy = Yd - y1

        # 边界处理
        x2 = np.clip(x2, 0, cols - 1)
        y2 = np.clip(y2, 0, rows - 1)

        # 初始化输出图像与权重图
        img_distorted = np.zeros((rows, cols), dtype=img.dtype)
        weight = np.zeros((rows, cols), dtype=img.dtype)

        # 扁平化处理以便索引
        v = img.ravel()

        # 计算权重和对应的索引
        # (1 - dx)*(1 - dy)
        w11 = (1 - dx.ravel()) * (1 - dy.ravel())
        idx11 = y1.ravel() * cols + x1.ravel()

        # dx*(1 - dy)
        w12 = dx.ravel() * (1 - dy.ravel())
        idx12 = y1.ravel() * cols + x2.ravel()

        # (1 - dx)*dy
        w21 = (1 - dx.ravel()) * dy.ravel()
        idx21 = y2.ravel() * cols + x1.ravel()

        # dx*dy
        w22 = dx.ravel() * dy.ravel()
        idx22 = y2.ravel() * cols + x2.ravel()

        # 使用bincount进行累加（替代MATLAB的accumarray）
        def weighted_accumulate(indices, weights, values, size):
            # 确保索引在有效范围内
            valid_mask = (indices >= 0) & (indices < size)
            indices = indices[valid_mask]
            weights = weights[valid_mask]
            values = values[valid_mask]

            # 使用bincount进行加权累加
            result = np.bincount(indices, weights=values * weights, minlength=size)
            weight_sum = np.bincount(indices, weights=weights, minlength=size)
            return result, weight_sum

        total_size = rows * cols

        # 累加四个部分的贡献
        distorted_flat = np.zeros(total_size)
        weight_flat = np.zeros(total_size)

        for indices, weights in [(idx11, w11), (idx12, w12), (idx21, w21), (idx22, w22)]:
            distorted_part, weight_part = weighted_accumulate(indices, weights, v, total_size)
            distorted_flat += distorted_part
            weight_flat += weight_part

        # 重塑回图像形状
        img_distorted = distorted_flat.reshape(rows, cols)
        weight = weight_flat.reshape(rows, cols)

        # 避免除0
        img_distorted = img_distorted / (weight + np.finfo(img.dtype).eps)

        return img_distorted

    def affine_transform_center(self, image, theta, scale):
        """
        Python 版仿射变换：绕中心旋转 + 缩放
        对应 MATLAB: affine_transform_center(I, theta, scale)
        """
        # 1. 获取图像高、宽
        h, w = image.shape[:2]
    
        # 2. 计算图像中心点
        center = (w / 2, h / 2)
    
        # 3. 获取旋转矩阵 (2x3)
        # getRotationMatrix2D 自动包含了：移到中心 -> 旋转缩放 -> 移回原位 的逻辑
        M = cv2.getRotationMatrix2D(center, theta, scale)
    
        # 4. 执行仿射变换
        # dsize=(w, h) 对应 MATLAB 的 'OutputView', imref2d(size(I))
        # 保持输出图像大小与原图一致，边缘填充黑色 (borderValue=0)
        output = cv2.warpAffine(image, M, dsize=(w, h), borderValue=0)
    
        return output


    def iterative_smooth(self,matrix, window_size=3, threshold=3.0, num_iter=3):
        """
        迭代鲁棒平滑去除异常值 (Python 版)
        -----------------------------------
        参数:
            matrix : 2D ndarray
                待处理矩阵 (如图像/位移场)
            window_size : int
                局部窗口大小 (默认 3)
            threshold : float
                异常判定倍数 (默认 3)
            num_iter : int
                迭代次数 (默认 3)
            use_open : bool
                是否使用形态学开操作去除孤立点 (默认 False)
            remove_isolated : bool
                是否基于连通域去除小簇孤立点 (默认 False)
            min_cluster_size : int
                小簇面积阈值 (配合 remove_isolated 使用)
        返回:
            matrix_fixed : 2D ndarray
                处理后的平滑矩阵
        """

        matrix_fixed = np.asarray(matrix, dtype=np.float64)

        for _ in range(num_iter):
            # 局部中值滤波
            local_median = medfilt2d(matrix_fixed, kernel_size=window_size)

            # 局部 MAD 估计 (鲁棒标准差)
            mad = np.abs(matrix_fixed - local_median)
            mad_map = 1.4826 * medfilt2d(mad, kernel_size=window_size)

            # 避免除零
            mad_map_safe = np.maximum(mad_map, 1e-6)

            # 异常点掩膜
            mask_outlier = np.abs(matrix_fixed - local_median) > threshold * mad_map_safe

            # 用局部中值修复异常点
            matrix_fixed[mask_outlier] = local_median[mask_outlier]

            # 四舍五入
            matrix_fixed = np.round(matrix_fixed)

        return matrix_fixed


    def run_simulation(self, image_path='hh929.jpg', dx=3, dy=3, k1=0, k2=0):
        """
        主仿真函数
        """
        # print("开始Hadamard成像仿真...")
        self.log_info("开始Hadamard成像仿真...")

        # 1. 生成Hadamard采样矩阵
        self.log_info("生成Hadamard采样矩阵...")
        self.pattern_matrix = hadamard(16)  # 16阶hadamard采样矩阵
        self.pattern_matrix_1 = (self.pattern_matrix + 1) / 2  # 正采样矩阵
        self.pattern_matrix_2 = -(self.pattern_matrix - 1) / 2  # 负采样矩阵

        # 初始化列表
        self.mirror_block_1 = [None] * 16
        self.mirror_block_2 = [None] * 16
        self.mirror_pattern_1 = [None] * 16
        self.mirror_pattern_2 = [None] * 16
        self.mirror_pattern = [None] * 16
        self.mirror_pattern_shift_1 = [None] * 16
        self.mirror_pattern_shift_2 = [None] * 16
        self.mirror_pattern_shift = [None] * 16
        self.mirror_pattern_shift_pinv = [None] * 16
        self.mirror_image_1 = [None] * 16
        self.mirror_image_2 = [None] * 16
        self.mirror_image_store = [None] * 30
        self.mirror_image = [None] * 16

        # 2. 读取和预处理图像
        self.log_info("读取和预处理图像...")
        try:
            # 尝试读取指定图像，如果失败则创建测试图像
            self.origin = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if self.origin is None:
                raise FileNotFoundError(f"无法找到图像文件: {image_path}")
        except:
            self.log_info(f"无法读取图像 {image_path}，创建测试图像...")
            # 创建测试图像：渐变图像
            self.origin = np.zeros((256, 256), dtype=np.float64)
            for i in range(256):
                for j in range(256):
                    self.origin[i, j] = (i + j) / (256 + 256)

        self.origin = self.origin.astype(np.float64) / 255.0

        # 如果不是灰度图像，则转换为灰度图像
        if len(self.origin.shape) == 3:
            self.origin = cv2.cvtColor(self.origin, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0

        # 裁剪图片大小
        self.origin = cv2.resize(self.origin, (64, 64))
        self.origin_store = self.origin.copy();

        m, n = self.origin.shape
        m = m // 8
        n = n // 8  # 镜像掩膜包含m×n个镜像掩膜块

        self.log_info(f"图像分块: {m} x {n}")

        # 3. 生成高分辨率输入图像
        sz = (10 * self.origin.shape[0], 10 * self.origin.shape[1])
        self.input_image = cv2.resize(self.origin, sz, interpolation=cv2.INTER_NEAREST)

        # 4. 初始化重建图像
        self.reconstruction_image = np.zeros((8 * m, 8 * n))
        self.reconstruction_image_shift = np.zeros((8 * m, 8 * n))

        # 5. 创建高斯卷积核（串扰）
        h = cv2.getGaussianKernel(31, 7)
        h = h @ h.T  # 创建2D高斯核
        h_cp = cp.asarray(h)  # 转为GPU核

        # 6. 生成镜像掩膜并进行采样仿真
        self.log_info("生成镜像掩膜和采样仿真...")
        pattern_matrix_shift = [[[] for _ in range(2 * n)] for _ in range(2 * m)]
        pattern_matrix_shift_pinv = [[None for _ in range(2 * n)] for _ in range(2 * m)]
        
        # 设置仿射参数
        theta = 0.05   # 角度
        scale = 1.002  # 缩放比例

        for i in range(16):
            self.log_info(f"处理掩膜模式 {i + 1}/16")

            # 提取当前行的正负掩膜
            row_i_1 = self.pattern_matrix_1[i, :]
            row_i_2 = self.pattern_matrix_2[i, :]

            # 重塑为4x4掩膜单元
            pattern_i_1 = row_i_1.reshape(4, 4).T
            pattern_i_2 = row_i_2.reshape(4, 4).T

            # 生成镜像掩膜块
            mirror_block_1_temp = np.hstack([pattern_i_1, np.fliplr(pattern_i_1)])
            self.mirror_block_1[i] = np.vstack([mirror_block_1_temp, np.flipud(mirror_block_1_temp)])

            mirror_block_2_temp = np.hstack([pattern_i_2, np.fliplr(pattern_i_2)])
            self.mirror_block_2[i] = np.vstack([mirror_block_2_temp, np.flipud(mirror_block_2_temp)])

            # 复制掩膜块获得完整镜像掩膜
            self.mirror_pattern_1[i] = np.tile(self.mirror_block_1[i], (m, n))
            self.mirror_pattern_2[i] = np.tile(self.mirror_block_2[i], (m, n))
            self.mirror_pattern[i] = self.mirror_pattern_1[i] - self.mirror_pattern_2[i]

            # 10倍上采样以实现1/10个像素偏移
            upsampled_size = (80 * m, 80 * n)
            mirror_pattern_1_upsampled = cv2.resize(self.mirror_pattern_1[i],
                                                    upsampled_size[::-1],  # OpenCV使用(width, height)
                                                    interpolation=cv2.INTER_NEAREST)
            mirror_pattern_2_upsampled = cv2.resize(self.mirror_pattern_2[i],
                                                    upsampled_size[::-1],
                                                    interpolation=cv2.INTER_NEAREST)

            # 掩膜偏移
            self.mirror_pattern_shift_1[i] = np.roll(mirror_pattern_1_upsampled, (dy, dx), axis=(0, 1))
            self.mirror_pattern_shift_2[i] = np.roll(mirror_pattern_2_upsampled, (dy, dx), axis=(0, 1))

            # 采样过程仿真
            #self.log_info("采样结果仿真掩膜1...")
            self.mirror_image_1[i] = self.input_image * self.mirror_pattern_shift_1[i]
            # self.log_info("开始桶型畸变仿真1...")
            # self.mirror_image_1[i] = self.apply_barrel_distortion(self.mirror_image_1[i], k1, k2)  # 桶形畸变           
            # NumPy数组 → CuPy数组 → GPU卷积 → NumPy数组
            # self.log_info("开始串扰仿真1...")
            img_cp = cp.asarray(self.mirror_image_1[i])
            img_conv_cp = cp_convolve(img_cp, h_cp, mode='reflect')
            self.mirror_image_1[i] = cp.asnumpy(img_conv_cp)
            # self.log_info("开始仿射仿真1...")
            self.mirror_image_1[i] = self.affine_transform_center(self.mirror_image_1[i], theta, scale)  # 仿射

            #self.log_info("采样结果仿真掩膜2...")
            self.mirror_image_2[i] = self.input_image * self.mirror_pattern_shift_2[i]
            # self.log_info("开始桶型畸变仿真2...")
            # self.mirror_image_2[i] = self.apply_barrel_distortion(self.mirror_image_2[i], k1, k2)  # 桶形畸变            
            # NumPy数组 → CuPy数组 → GPU卷积 → NumPy数组
            # self.log_info("开始串扰仿真2...")
            img_cp = cp.asarray(self.mirror_image_2[i])
            img_conv_cp = cp_convolve(img_cp, h_cp, mode='reflect')
            self.mirror_image_2[i] = cp.asnumpy(img_conv_cp)
            # self.log_info("开始仿射仿真2...")
            self.mirror_image_2[i] = self.affine_transform_center(self.mirror_image_2[i], theta, scale)  # 仿射

            self.mirror_image[i] = self.mirror_image_1[i] - self.mirror_image_2[i]

            # 稀疏块平均下采样
            self.mirror_image[i] = self.sparse_block_mean_downsample(self.mirror_image[i], 40)

            # 存储采样结果
             # self.mirror_image_store[i] = mirror_image.copy()
            if 1 <= i <= 15:  # 第1-15次（索引0-14）
                # mirror_image_1 存储在索引 0-14
                self.mirror_image_store[i - 1] = self.sparse_block_mean_downsample(self.mirror_image_1[i],40).copy()
                # mirror_image_2 存储在索引 15-29
                self.mirror_image_store[i + 14] = self.sparse_block_mean_downsample(self.mirror_image_2[i],40).copy()

            # 采样过程仿真（注意要先平均下采样再最近邻上采样）            
            self.mirror_image[i] = cv2.resize(self.mirror_image[i],
                                              (8 * n, 8 * m),  # OpenCV使用(width, height)
                                              interpolation=cv2.INTER_NEAREST)

            # 下采样掩膜
            self.mirror_pattern_1[i] = self.sparse_block_mean_downsample(
                cv2.resize(self.mirror_pattern_1[i], upsampled_size[::-1],
                           interpolation=cv2.INTER_NEAREST), 10)
            self.mirror_pattern_2[i] = self.sparse_block_mean_downsample(
                cv2.resize(self.mirror_pattern_2[i], upsampled_size[::-1],
                           interpolation=cv2.INTER_NEAREST), 10)

            self.mirror_pattern_shift_1[i] = self.sparse_block_mean_downsample(
                self.mirror_pattern_shift_1[i], 10)
            self.mirror_pattern_shift_2[i] = self.sparse_block_mean_downsample(
                self.mirror_pattern_shift_2[i], 10)

            self.mirror_pattern_shift[i] = self.mirror_pattern_shift_1[i] - self.mirror_pattern_shift_2[i]

            # 获得偏移后的调制矩阵
            for a in range(2 * m):
                for b in range(2 * n):
                    block_data = self.mirror_pattern_shift[i][a * 4:(a + 1) * 4, b * 4:(b + 1) * 4].flatten()
                    pattern_matrix_shift[a][b].append(block_data)

        # 8. 重建图像
        self.log_info("重建图像...")
        for i in range(16):
            self.reconstruction_image += self.mirror_image[i] * self.mirror_pattern[i]
            # self.reconstruction_image_shift += 16 * self.mirror_image[i] * self.mirror_pattern_shift_pinv[i]

        # 9. 归一化
        self.origin = (self.origin - np.min(self.origin)) / (np.max(self.origin) - np.min(self.origin))
        self.lowres = self.sparse_block_mean_downsample(self.origin, 4)
        # self.lowres = cv2.resize(self.lowres, (8 * n, 8 * m), interpolation=cv2.INTER_NEAREST)

        self.log_info("仿真完成!")
        return self.reconstruction_image,self.mirror_image_store, self.origin_store

    def safe_nanmean(self, arr):
        """
        安全的nanmean计算，避免空数组导致的警告
        """
        if arr.size == 0:
            return np.nan
        return np.nanmean(arr)

    def estimate_shift(self):
        """
        偏移估计函数 - 修复版本，避免警告
        """
        self.log_info("开始偏移估计...")

        m, n = self.origin.shape
        m = m // 8
        n = n // 8

        self.shift_estimate_x = np.zeros((2 * m, 2 * n))
        self.shift_estimate_y = np.zeros((2 * m, 2 * n))

        eps = 1e-10  # 防止除零的小量

        for a in range(2 * m):
            for b in range(2 * n):
                shift_x = 0
                shift_y = 0

                # ========== 计算上下差值 ==========
                up_valid = False
                down_valid = False
                up = 0
                down = 0

                # 检查上边界是否有效
                if a > 0:
                    try:
                        up_diff = (self.reconstruction_image[(a) * 4, (b) * 4: (b + 1) * 4] -
                                   self.reconstruction_image[(a) * 4 - 1, (b) * 4: (b + 1) * 4])
                        up_sum = (self.reconstruction_image[(a) * 4, (b) * 4: (b + 1) * 4] +
                                  self.reconstruction_image[(a) * 4 - 1, (b) * 4: (b + 1) * 4] + eps)

                        # 使用安全的nanmean计算
                        ratio = up_diff / up_sum
                        up_val = self.safe_nanmean(ratio)
                        if not np.isnan(up_val):
                            up = up_val
                            up_valid = True
                    except:
                        up = 0

                # 检查下边界是否有效
                if a < 2 * m - 1:
                    try:
                        down_diff = (self.reconstruction_image[(a + 1) * 4, (b) * 4: (b + 1) * 4] -
                                     self.reconstruction_image[(a + 1) * 4 - 1, (b) * 4: (b + 1) * 4])
                        down_sum = (self.reconstruction_image[(a + 1) * 4, (b) * 4: (b + 1) * 4] +
                                    self.reconstruction_image[(a + 1) * 4 - 1, (b) * 4: (b + 1) * 4] + eps)

                        ratio = down_diff / down_sum
                        down_val = self.safe_nanmean(ratio)
                        if not np.isnan(down_val):
                            down = down_val
                            down_valid = True
                    except:
                        down = 0

                if up_valid and down_valid:
                    shift_x = int(round(10 * (up + down) / 2))
                elif up_valid:
                    shift_x = int(round(10 * up))
                elif down_valid:
                    shift_x = int(round(10 * down))

                # ========== 计算左右差值 ==========
                left_valid = False
                right_valid = False
                left = 0
                right = 0

                # 检查左边界是否有效
                if b > 0:
                    try:
                        left_diff = (self.reconstruction_image[(a) * 4: (a + 1) * 4, (b - 1) * 4] -
                                     self.reconstruction_image[(a) * 4: (a + 1) * 4, (b - 1) * 4 - 1])
                        left_sum = (self.reconstruction_image[(a) * 4: (a + 1) * 4, (b - 1) * 4] +
                                    self.reconstruction_image[(a) * 4: (a + 1) * 4, (b - 1) * 4 - 1] + eps)

                        ratio = left_diff / left_sum
                        left_val = self.safe_nanmean(ratio)
                        if not np.isnan(left_val):
                            left = left_val
                            left_valid = True
                    except:
                        left = 0

                # 检查右边界是否有效
                if b < 2 * n - 1:
                    try:
                        right_diff = (self.reconstruction_image[(a) * 4: (a + 1) * 4, b * 4] -
                                      self.reconstruction_image[(a) * 4: (a + 1) * 4, b * 4 - 1])
                        right_sum = (self.reconstruction_image[(a) * 4: (a + 1) * 4, b * 4] +
                                     self.reconstruction_image[(a) * 4: (a + 1) * 4, b * 4 - 1] + eps)

                        ratio = right_diff / right_sum
                        right_val = self.safe_nanmean(ratio)
                        if not np.isnan(right_val):
                            right = right_val
                            right_valid = True
                    except:
                        right = 0

                if left_valid and right_valid:
                    shift_y = int(round(10 * (left + right) / 2))
                elif left_valid:
                    shift_y = int(round(10 * left))
                elif right_valid:
                    shift_y = int(round(10 * right))

                self.shift_estimate_x[a, b] = shift_x
                self.shift_estimate_y[a, b] = shift_y

        # ##平滑异常值##
        # 1. Canny 边缘检测 -> mask（True 表示边缘）
        canny_sigma = 1.5
        canny_low_thresh = 0.05
        mask = canny(
            self.lowres,
            sigma=canny_sigma,
            low_threshold=canny_low_thresh,  # 粗略对应 MATLAB 的 0.05
            high_threshold=None  # 让函数自己算高阈值
        )
        # 2. regionfill 替代：用 biharmonic inpainting 在 mask 区域插值
        # skimage.restoration.inpaint.inpaint_biharmonic:
        # mask=True 的位置会被“填充”（平滑内插）
        self.shift_estimate_x = inpaint.inpaint_biharmonic(
            self.shift_estimate_x,
            mask,
            channel_axis=None
        )
        self.shift_estimate_y = inpaint.inpaint_biharmonic(
            self.shift_estimate_y,
            mask,
            channel_axis=None
        )

        # 调用 iterative_smooth 迭代平滑
        self.shift_estimate_x = self.iterative_smooth(self.shift_estimate_x, 7, 0.3, 3)
        self.shift_estimate_y = self.iterative_smooth(self.shift_estimate_y, 7, 0.3, 3)

        self.log_info("偏移估计完成!")
        return self.shift_estimate_x, self.shift_estimate_y

        # 计算RMSE
        rmse_direct = np.sqrt(np.mean((self.origin - self.reconstruction_image) ** 2))
        rmse_pinv = np.sqrt(np.mean((self.origin - self.reconstruction_image_shift) ** 2))

        self.log_info(f"Direct Reconstruction RMSE: {rmse_direct:.6f}")
        self.log_info(f"Pseudo-inverse Reconstruction RMSE: {rmse_pinv:.6f}")

def main():
    """
    主函数
    """
    # 创建仿真实例
    simulator = HadamardImagingSimulation()

    # 日志初始化
    setup_logging()

    # 获取 test 文件夹中的所有图片路径
    image_paths = glob.glob(os.path.join('/root/SPINet/data_generation/usaf/', '*.jpg'))  # 假设是 jpg 格式，你可以根据需要调整

    # 用于存储所有图片的仿真结果
    all_mirror_images = []
    all_shifts_x = []
    all_shifts_y = []
    all_origin = []

    # 批量处理所有图片
    for image_path in image_paths:
        try:

            # 获取 dx 和 dy 的随机值，范围是 1 到 10
            dx = random.randint(1, 10)
            dy = random.randint(1, 10)
            # 运行仿真
            _, mirror_image_store,  origin = simulator.run_simulation(
                image_path=image_path,
                dx=dx, dy=dy,  # 偏移尺寸
                k1=0, k2=0  # 桶形畸变参数
            )

            # 获取偏移估计
            shift_x, shift_y = simulator.estimate_shift()

            # 将结果添加到列表中
            all_mirror_images.append(mirror_image_store)  # 扁平化
            all_shifts_x.append(shift_x)  # 扁平化
            all_shifts_y.append(shift_y)  # 扁平化
            all_origin.append(origin)  # 扁平化

        except Exception as e:
            simulator.log_info(f"处理图片 {image_path} 时出现错误: {e}")

    # 将镜像图像、偏移量和低分辨率图像调整为适合 U-Net 格式的形状
    def preprocess_for_unet(all_mirror_images, all_shifts_x, all_shifts_y, all_origin, height, width):
        # 将 mirror_image_store 变为 (num_images, height, width, 1)
        mirror_images = np.array(all_mirror_images).reshape((-1, height, width, 30))

        # 将 shift_x 和 shift_y 转换为 (num_images, height, width, 1)
        shifts_x = np.array(all_shifts_x).reshape((-1, height, width, 1))
        shifts_y = np.array(all_shifts_y).reshape((-1, height, width, 1))

        # 将 lowres 变为 (num_images, height, width, 1)
        origin_images = np.array(all_origin).reshape((-1, height*4, width*4, 1))

        # 确保它们的维度一致，批量大小维度匹配（假设没有批量维度，只有单个样本）
        # 拼接沿最后一个维度（即通道维度）
        XTrain = np.concatenate([mirror_images, shifts_x, shifts_y], axis=-1)

        # YTrain 形状为 (num_images, height, width, 1)
        YTrain = origin_images

        return XTrain, YTrain

    # 假设你的图像大小为 height=64, width=64
    height, width = 16, 16

    # 获取处理后的数据
    XTrain, YTrain = preprocess_for_unet(all_mirror_images, all_shifts_x, all_shifts_y, all_origin, height, width)
    
    # 对偏移矩阵归一化
    XTrain[:, :, :, [30, 31]] = XTrain[:, :, :, [30, 31]] / 10

    # 保存为 .npy 格式
    np.save('/root/SPINet/data_generation/train_data/XTrain_Un.npy', XTrain)
    np.save('/root/SPINet/data_generation/train_data/YTrain_Un.npy', YTrain)

    simulator.log_info("所有数据已保存为 XTrain.npy 和 YTrain.npy")


if __name__ == "__main__":
    # 检查必要的包
    try:
        import cv2
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.linalg import hadamard
        from scipy import ndimage
        from scipy.signal import convolve2d
        from scipy.interpolate import griddata

        print("All required packages are installed, starting simulation...")
        main()
    except ImportError as e:
        print(f"Missing required package: {e}")
        print("Please install using: pip install opencv-python numpy matplotlib scipy scikit-learn")