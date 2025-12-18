import numpy as np # type: ignore
from skimage import util, img_as_float, img_as_ubyte # pyright: ignore[reportMissingModuleSource]
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim # pyright: ignore[reportMissingImports]
import torch # pyright: ignore[reportMissingImports]

def add_gaussian_noise(img, sigma=25):
    imgf = img_as_float(img)
    noisy = util.random_noise(imgf, mode='gaussian', var=(sigma/255.0)**2)
    return img_as_ubyte(noisy)

def to_tensor(img):
    """HxW uint8 grayscale -> torch tensor 1x1xHxW float32 [0,1]"""
    arr = img.astype('float32') / 255.0
    if arr.ndim == 2:
        arr = arr[None, None, :, :]
    else:
        # If color, convert to CxHxW
        arr = arr.transpose(2,0,1)[None, ...]
    return torch.from_numpy(arr)

def to_image(tensor):
    """tensor 1x1xHxW -> HxW uint8"""
    arr = tensor.squeeze(0).cpu().numpy()
    if arr.shape[0] == 1:
        im = (arr[0] * 255.0).clip(0,255).astype('uint8')
    else:
        im = (arr.transpose(1,2,0) * 255.0).clip(0,255).astype('uint8')
    return im

def compute_metrics(original, noisy, denoised):
    return {
        "PSNR_noisy": psnr(original, noisy),
        "PSNR_denoised": psnr(original, denoised),
        "SSIM_noisy": ssim(original, noisy, data_range=255),
        "SSIM_denoised": ssim(original, denoised, data_range=255),
    }

def estimate_noise_sigma(img):
    """
    Estimate AWGN sigma from image using Median Absolute Deviation on wavelet-like high frequency
    Good for grayscale images. Returns sigma in intensity units (0-255).
    """
    if img.ndim == 3:
        # convert to luminance
        img_gray = 0.299*img[...,0] + 0.587*img[...,1] + 0.114*img[...,2]
    else:
        img_gray = img.copy()
    # compute first-order high-pass (simple for robust estimate)
    H = img_gray.astype(np.float32)
    # use Laplacian filter to estimate high-frequency
    lap = np.abs(
        -1*H + 0.25*(np.roll(H,1,axis=0)+np.roll(H,-1,axis=0)+np.roll(H,1,axis=1)+np.roll(H,-1,axis=1))
    )
    # MAD estimate on laplacian values
    med = np.median(lap)
    mad = np.median(np.abs(lap - med))
    # convert MAD approx -> sigma. Use factor empirically ~1.4826 but laplacian scale needs more tuning.
    sigma_est = mad / 0.6745
    # Bound and return in 0-255 scale
    sigma_est = float(np.clip(sigma_est, 0.5, 80.0))
    return sigma_est
