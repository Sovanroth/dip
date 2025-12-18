import numpy as np
from skimage.restoration import denoise_nl_means
from utils import to_tensor, to_image, estimate_noise_sigma
import torch
from scipy.ndimage import gaussian_filter

def cnn_denoise(model, image_uint8, device):
    """
    image_uint8: HxW uint8 grayscale or HxWx3 color
    Model is grayscale DnCNN; if color, convert to grayscale first (or process per-channel)
    Returns denoised uint8 grayscale image HxW
    """
    model.eval()
    if image_uint8.ndim == 3:
        # convert to luminance for grayscale model
        import skimage.color as sc
        image_gray = (sc.rgb2gray(image_uint8) * 255.0).astype('uint8')
    else:
        image_gray = image_uint8

    with torch.no_grad():
        t = to_tensor(image_gray).to(device)
        out = model(t)
    den = to_image(out)
    return den

def adaptive_selective_nlm(denoised_uint8, noisy_uint8, sigma_est, patch_size_base=5):
    """
    Apply Non-Local Means adaptively:
    - compute residual = |noisy - denoised|
    - create mask where residual > threshold (threshold proportional to sigma_est)
    - for masked regions apply stronger NLM using h scaled by sigma_est
    - we compute NLM across whole image (faster in skimage) and blend in mask
    """
    den = denoised_uint8
    noisy = noisy_uint8
    # residual and mask
    residual = np.abs(noisy.astype(np.int16) - den.astype(np.int16)).astype(np.uint8)
    # threshold ~ 0.6 * sigma_est
    thr = max(4, int(0.6 * sigma_est))
    mask = residual > thr

    # compute h parameter for nlm in normalized units (0..1)
    # skimage expects float image in range [0,1] for denoise_nl_means h parameter roughly ~ sigma/255
    # We scale h higher than baseline to be stronger where sigma is big.
    h = float(min(0.5, (sigma_est / 255.0) * 1.4))  # tunable multiplier

    patch_size = patch_size_base if sigma_est < 20 else patch_size_base + 2
    patch_distance = 6 if sigma_est < 25 else 10

    # denoise whole image with those parameters
    den_float = den.astype(np.float32) / 255.0
    nlm = denoise_nl_means(den_float, patch_size=patch_size, patch_distance=patch_distance,
                           h=h, fast_mode=False, channel_axis=None)
    nlm_img = (nlm * 255.0).astype(np.uint8)

    # Blend: use nlm only on mask, and keep denoised elsewhere. Smooth the mask edges.
    # Smooth mask edges with small gaussian
    mask_blur = gaussian_filter(mask.astype(np.float32), sigma=1.0)
    mask_blend = np.clip(mask_blur[..., None] if nlm_img.ndim==3 else mask_blur, 0.0, 1.0)

    # Blend per-pixel
    refined = (nlm_img.astype(np.float32) * mask_blend + den.astype(np.float32) * (1.0 - mask_blend)).astype(np.uint8)

    return refined, mask

def unsharp_mask(image_uint8, radius=1.0, amount=0.8):
    """
    Simple unsharp mask to restore small details after denoising.
    image_uint8: HxW uint8
    """
    img = image_uint8.astype(np.float32)
    blurred = gaussian_filter(img, sigma=radius)
    mask = img - blurred
    res = img + amount * mask
    res = np.clip(res, 0, 255).astype(np.uint8)
    return res
