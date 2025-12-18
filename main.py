# main.py
import os, torch # pyright: ignore[reportMissingImports]
from skimage import io, color # pyright: ignore[reportMissingModuleSource]
from model import DnCNN
from denoise_pipeline import cnn_denoise, adaptive_selective_nlm, unsharp_mask
from utils import estimate_noise_sigma

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load model (make sure dncnn_gray.pth exists in working dir; else the script can try downloading)
    model = DnCNN(channels=1, num_of_layers=17).to(device)  # <-- important change
    weights_path = "./dncnn_gray.pth"

    if not os.path.exists(weights_path):
        print("Weights not found. Please place dncnn_gray.pth in your project folder.")
    else:
        try:
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict, strict=True)  # strict=True ensures correct layer matching
            print("Pretrained DnCNN weights loaded successfully.")
        except Exception as e:
            print("Could not load pretrained weights:", e)

    # Load your noisy image
    input_path = "/Users/sovanrothnath/Downloads/MITE_SOVANROTH_FINAL_PROJECT_DIP/data/noise_image.png"
    if not os.path.exists(input_path):
        raise FileNotFoundError("Input not found: " + input_path)
    img = io.imread(input_path)
    if img.ndim == 3:
        # Keep a copy of color if we wish to reconstruct color later.
        color_img = img.copy()
        img_gray = (color.rgb2gray(img) * 255.0).astype('uint8')
    else:
        color_img = None
        img_gray = img

    # Estimate noise sigma from the noisy image
    sigma_est = estimate_noise_sigma(img)
    print(f"Estimated noise sigma (approx): {sigma_est:.2f}")

    # Step 1: CNN denoising
    denoised = cnn_denoise(model, img_gray, device)
    print("CNN denoising done.")

    # Step 2: Adaptive selective NLM refinement
    refined, mask = adaptive_selective_nlm(denoised, img_gray, sigma_est)
    print("Adaptive selective NLM done. Masked pixels count:", int(mask.sum()))

    # Step 3: Unsharp mask to restore details
    final = unsharp_mask(refined, radius=1.0 if sigma_est < 30 else 1.5, amount=0.7)

    # Save results
    os.makedirs("results", exist_ok=True)
    from PIL import Image # pyright: ignore[reportMissingImports]
    Image.fromarray(img_gray).save("results/input_gray.png")
    Image.fromarray(denoised).save("results/denoised_cnn.png")
    Image.fromarray(refined).save("results/refined_nlm.png")
    Image.fromarray(final).save("results/final_cleaned.png")
    print("Saved: results/input_gray.png, denoised_cnn.png, refined_nlm.png, final_cleaned.png")

if __name__ == "__main__":
    main()
