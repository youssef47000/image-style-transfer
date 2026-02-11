# Image Style Transfer 

Ce projet implémente un algorithme de **Transfert de Style Neuronal** utilisant PyTorch et un modèle VGG19 pré-entraîné.

Contrairement aux approches partant d'un bruit aléatoire, ce script initialise l'image générée à partir de l'image de contenu originale. Cela permet de conserver une structure plus fidèle et d'accélérer la convergence de l'optimisation.

## Comparatif des Résultats

L'image ci-dessous illustre le processus de fusion : le style de *La Nuit Étoilée* est appliqué sur une photo de montagne.

<table>
  <tr>
    <td align="center">
      <img src="image_cible/test.jpg" width="250" />
      <br>
      <b>Contenu (Cible)</b>
    </td>
    <td align="center">
      <img src="image_style/La Nuit etoilee.jpg" width="250" />
      <br>
      <b>Style</b>
    </td>
    <td align="center">
      <img src="style_transfer_result_1770801099.jpg" width="600" />
      <br>
      <b>Résultat</b>
    </td>
  </tr>
</table>

## Utilisation

1.  Modifier les chemins des images dans le fichier `Image_Style_Transfer.py` pour choisir vos propres images cible et style.
2.  Lancer le script :
    ```bash
    python Image_Style_Transfer.py
    ```
3.  Le résultat est sauvegardé automatiquement à la fin du traitement.