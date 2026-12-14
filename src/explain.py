import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

class GradCAM:
    """Grad-CAM for the final convolutional feature map."""
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        target = model.features
        target.register_forward_hook(self._forward_hook)
        target.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, input_tensor, class_index=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        if class_index is None:
            class_index = int(logits.argmax(1).item())
        logits[:, class_index].sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)
        return logits.detach(), cam

def overlay_heatmap(image: Image.Image, cam, alpha=0.38):
    import matplotlib.cm as cm
    image = image.convert("RGB").resize((cam.shape[1], cam.shape[0]))
    heat = (cm.get_cmap("jet")(cam)[..., :3] * 255).astype(np.uint8)
    heat_img = Image.fromarray(heat).resize(image.size)
    return Image.blend(image, heat_img, alpha)
