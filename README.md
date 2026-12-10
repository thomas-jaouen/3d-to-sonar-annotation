# Annotation sonar à partir d’une paire stéréo

Depuis la racine du dépôt, avec Python 3 et PowerShell.

```powershell
python -m pip install .
sonar-poc --out sample/sonar_poc
```

La scène synthétique contient un carré uni à 2 m (18 px de disparité) sur un fond à 7,2 m (5 px). Le seuil par défaut de 12 px retient les points jusqu’à 3 m dans le repère de la caméra. La détection est donc un filtre de proximité, sans distinction de classes.

Le programme calcule la disparité entière par appariement de blocs sur les images rectifiées, rejette les appariements ambigus, puis reconstruit les pixels retenus en 3D avec `Z = fx × baseline / disparité`. Il applique la transformation rigide caméra gauche → sonar et convertit les points en distance oblique et azimut. Un filtre d’élévation conserve les points dans l’ouverture verticale du sonar. Chaque point conservé active une case du raster polaire.

- `disparity_px.npy` contient la disparité en pixels, avec NaN pour les estimations invalides. `disparity.png` en donne un aperçu.
- `disparity_reference.png` montre la disparité géométrique connue de la démo. L’appariement peut rejeter le centre du carré, car son intensité est uniforme.
- `stereo_mask.png` contient la détection 2D et `sonar_mask.png` contient le masque binaire projeté.
- `sonar_overlay.png` montre les cases activées en rouge sur l’image sonar.
- `sonar_reference.png` contient la projection de la disparité exacte et du carré connu. L’IoU sonar mesure l’effet de l’estimation stéréo et du seuillage sur la projection. La référence utilise le même modèle sonar et ne valide pas celui-ci sur un capteur réel.

## Passer aux données du papier

```powershell
sonar-poc --left gauche.png --right droite.png --sonar sonar.png --calibration calibration.json --min-disparity 12 --max-disparity 32 --out sample/essai_reel
```

Fournir un triplet synchronisé, avec les deux images optiques déjà rectifiées. Le modèle suppose des abscisses de points principaux identiques après rectification. Si elles diffèrent, il faut prendre en compte leur écart dans la conversion disparité–profondeur. Utiliser les intrinsèques rectifiés et la baseline réelle, puis exprimer l’extrinsèque par rapport au repère de la **caméra gauche rectifiée**.

Le mode démo génère un exemple de `calibration.json`. Les longueurs sont en mètres, les angles en degrés, et `sonar_from_left` est une matrice homogène 4 × 4. Dans chaque repère, X pointe à droite, Y vers le bas et Z vers l’avant. `sonar_shape` est donné dans l’ordre lignes, colonnes. Le code attend une grille polaire à pas constants, avec distance croissante vers le bas et azimut croissant vers la droite. Adapter la rastérisation si les données sont affichées en éventail cartésien ou utilisent des angles de faisceaux non uniformes.

Régler la limite de recherche au-dessus de la disparité attendue pour l’objet le plus proche et choisir le seuil avec `d_min = fx × baseline / Z_max`. Sur des données réelles, vérifier la superposition sur quelques cibles identifiables dans les deux modalités avant de produire des annotations. Les cases actives représentent des surfaces vues par la caméra et projetées dans le champ acoustique. Les cases non couvertes peuvent inclure des ombres, des occlusions et des surfaces visibles uniquement au sonar. Pour l’entraînement, traiter ces zones comme inconnues tant qu’elles n’ont pas été vérifiées.

## Tests

Depuis la racine du dépôt, après installation du paquet.

```powershell
python -m unittest discover -s test -v
```

### Couverture du code

```powershell
python -m pip install ".[test]"
python -m coverage run -m unittest discover -s test
python -m coverage report
```

Les 9 tests couvrent **95,2 %** du code du paquet `ape` selon la mesure combinée des instructions et des branches. Ils exécutent **103 instructions sur 106 (97,2 %)** et **15 branches sur 18 (83,3 %)**.
