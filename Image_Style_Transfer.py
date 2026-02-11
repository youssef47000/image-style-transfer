import random
import time

from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.optim as optim
from torchvision import transforms, models


def load_image(img_path, max_size=400, shape=None):
    # Charge une image et la redimensionne si elle est trop grande

    image = Image.open(img_path).convert('RGB')

    # Si l’image est trop grande, on la réduit
    if max(image.size) > max_size:
        size = max_size
    else:
        size = max(image.size)


    if shape is not None:
        size = shape

    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),  # passe de [0,255] à [0,1]
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225)
        )
    ])

    # On enlève le canal alpha s’il existe et on ajoute la dimension batch
    image = transform(image)[:3, :, :].unsqueeze(0)

    return image


def im_convert(tensor):
    # Sert à reconvertir un tensor en image affichable
    image = tensor.to("cpu").clone().detach()
    image = image.numpy().squeeze()
    image = image.transpose(1, 2, 0)

    # On annule la normalisation
    image = image * np.array((0.229, 0.224, 0.225)) + np.array((0.485, 0.456, 0.406))
    image = image.clip(0, 1)
    return image


def imshow(img):
    # Juste pour afficher une image
    plt.figure(1)
    plt.imshow(img)
    plt.show()


if __name__ == '__main__':

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    # ================= Chargement des images =================

    content = load_image('image_cible/test.jpg').to(device)

    # On force le style à avoir la même taille que content
    # sinon les calculs de Gram matrix ne marchent pas
    style = load_image('image_style/La Nuit etoilee.jpg', shape=content.shape[-2:]).to(device)

    imshow(im_convert(content))
    imshow(im_convert(style))

    vgg = models.vgg19(pretrained=True).features
    vgg = vgg.to(device)

    # On bloque les poids de VGG
    # On veut optimiser seulement l'image target
    for param in vgg.parameters():
        param.requires_grad_(False)

    def get_features(image, model, layers=None):
        # Passe l’image dans VGG et récupère certaines couches

        if layers is None:
            layers = {
                '0': 'conv0',
                '5': 'conv5',
                '10': 'conv10',
                '19': 'conv19',
            }

        features = {}
        x = image

        # On traverse le réseau couche par couche
        for name, layer in model._modules.items():
            x = layer(x)
            if name in layers:
                features[layers[name]] = x

        return features

    # On crée l’image cible à partir du content
    # C’est elle qu’on va modifier
    target = content.clone().requires_grad_(True).to(device)

    # On récupère les features des deux images
    content_features = get_features(content, vgg)
    style_features = get_features(style, vgg)

    def gram_matrix(tensor):
        # La Gram matrix permet de capturer le style (corrélation entre filtres)

        b, n_f, h, w = tensor.size()

        # On met les filtres en lignes et les pixels en colonnes
        features = tensor.view(n_f, h * w)

        # Produit matriciel pour voir quelles features s’activent ensemble
        gram = torch.mm(features, features.t())

        return gram / (h * w)

    style_weights = {
        'conv0': 1.0,
        'conv5': 0.8,
        'conv10': 0.6,
        'conv19': 0.1
    }

    style_grams = {
        layer: gram_matrix(style_features[layer])
        for layer in style_features
    }

    optimizer = optim.Adam([target], lr=0.003)

    alpha = 1e2  # importance du style
    beta = 1     # importance du contenu

    for i in range(2000):

        optimizer.zero_grad()

        # Features de l’image target actuelle
        target_features = get_features(target, vgg)

        target_grams = {
            layer: gram_matrix(target_features[layer])
            for layer in target_features
        }

        # ----- Content loss -----
        # On garde la structure globale (conv19)
        content_loss = torch.mean(
            (target_features['conv19'] - content_features['conv19']) ** 2
        )

        # ----- Style loss -----
        style_loss = 0

        for layer in target_grams:
            layer_loss = torch.mean(
                (style_grams[layer] - target_grams[layer]) ** 2
            )
            style_loss += layer_loss * style_weights[layer]

        # Loss totale
        total_loss = (style_loss * alpha) + (content_loss * beta)

        if i % 10 == 0:
            print(
                f"Step {i}, Total Loss: {total_loss.item():.4f}, "
                f"Content: {content_loss.item():.4f}, "
                f"Style: {style_loss.item():.4f}"
            )

        total_loss.backward()
        optimizer.step()

    final_img = im_convert(target)
    plt.imshow(final_img)
    plt.axis('off')
    plt.title('Result')
    plt.show()

    plt.imsave(f"style_transfer_result_{int(time.time())}.jpg", final_img)
