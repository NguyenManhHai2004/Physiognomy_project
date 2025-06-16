import torch
from torchvision import transforms
from PIL import Image

label_map = {0: 'Mặt trái tim', 1: 'Mặt thuôn dài', 2: 'Mặt bầu dục', 3: 'Mặt tròn', 4: 'Mặt vuông'}

def predict_faceshape(image_path):
    model = torch.load(
        "D:/FULearning/Summer25/DAT301m/Project/Test/Tx/faceshape_efficentnet_B4.pth",
        map_location='cpu',
        weights_only=False
    )
    model.eval()

    image = Image.open(image_path).convert("RGB")
    preprocess = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        _, predicted_class = torch.max(outputs, 1)

    predicted_label = label_map.get(predicted_class.item(), "Unknown")
    return f"Hình dáng mặt: {predicted_label}"
