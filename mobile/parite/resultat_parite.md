# Parité PC (chaîne figée, réglages par défaut d'OpenCV) / téléphone

- Téléphone : samsung SM-A356E (Android 17)
- Lot : 214 images de VALIDATION (aucune image de test), chaîne figée le 2026-12-28 15:05:35
- Images reçues identiques (SHA-256) : 214 / 214

| Contrôle | Résultat |
|---|---|
| Images entièrement identiques (plaques, boîtes, segmentation, lecture) | **138 / 214** |
| Même nombre de plaques détectées | 214 / 214 |
| Plaques : PC / téléphone | 225 / 225 |
| Boîte YOLO identique au pixel près | 225 / 225 |
| Écart maximal de confiance YOLO | 3.25e-04 |
| Segmentation identique (mêmes boîtes de caractères) | 165 / 225 |
| Classes lues identiques | 167 / 225 |
| Texte final identique | **180 / 225** |
| Type de plaque identique | 224 / 225 |
| Temps médian par image : PC / téléphone | 81.6 ms / 62.8 ms |

## Écarts

- ma_20200614_131905_contrast.jpg plaque 1 : PC « 609008WW » (Maroc provisoire (WW), boîte [250, 159, 403, 194], 8 car.) / téléphone « 609008WW » (Maroc provisoire (WW), boîte [250, 159, 403, 194], 8 car.)
- ma_20200614_131924_contrast.jpg plaque 2 : PC « 446 » (Latine, boîte [434, 204, 517, 250], 3 car.) / téléphone « 4ZH » (Latine, boîte [434, 204, 517, 250], 3 car.)
- ma_20200614_131937-0-_contrast.jpg plaque 1 : PC « 609008WW » (Maroc provisoire (WW), boîte [178, 96, 286, 124], 8 car.) / téléphone « 609008WW » (Maroc provisoire (WW), boîte [178, 96, 286, 124], 8 car.)
- ma_20200614_132000_contrast.jpg plaque 1 : PC « EFIL » (Latine, boîte [368, 155, 481, 213], 4 car.) / téléphone « 4EFIL » (Latine, boîte [368, 155, 481, 213], 5 car.)
- ma_20200614_161347-0-_contrast.jpg plaque 1 : PC « 675SS4 » (Latine, boîte [127, 225, 288, 256], 6 car.) / téléphone « 675SG4 » (Latine, boîte [127, 225, 288, 256], 6 car.)
- ma_20200614_161347_contrast.jpg plaque 1 : PC « S7586AS » (Latine, boîte [192, 202, 314, 227], 7 car.) / téléphone « S75S6AS » (Latine, boîte [192, 202, 314, 227], 7 car.)
- ma_20200614_161354_contrast.jpg plaque 1 : PC « 2600811 » (Latine, boîte [271, 170, 400, 195], 7 car.) / téléphone « 2600811 » (Latine, boîte [271, 170, 400, 195], 7 car.)
- ma_20200614_161355_contrast.jpg plaque 1 : PC « 26008IJI » (Latine, boîte [257, 209, 417, 237], 8 car.) / téléphone « 280081II » (Latine, boîte [257, 209, 417, 237], 8 car.)
- ma_20200614_161505_contrast.jpg plaque 1 : PC « 310S7P6 » (Latine, boîte [108, 84, 248, 116], 7 car.) / téléphone « 310S7P6 » (Latine, boîte [108, 84, 248, 116], 7 car.)
- ma_20200614_161511_contrast.jpg plaque 1 : PC « EZ110NNW » (Latine, boîte [117, 125, 231, 190], 8 car.) / téléphone « EZ110VNW » (Latine, boîte [117, 125, 231, 190], 8 car.)
- ma_20200614_161522_contrast.jpg plaque 1 : PC « 107117Z » (Latine, boîte [291, 124, 479, 189], 7 car.) / téléphone « 1071172 » (Latine, boîte [291, 124, 479, 189], 7 car.)
- ma_20200614_161553_contrast.jpg plaque 1 : PC « BRI418 » (Latine, boîte [214, 117, 337, 144], 6 car.) / téléphone « BRI418 » (Latine, boîte [214, 117, 337, 144], 6 car.)
- ma_20200614_161557_contrast.jpg plaque 1 : PC « 2N491961 » (Latine, boîte [94, 134, 232, 166], 8 car.) / téléphone « 2N491961 » (Latine, boîte [94, 134, 232, 166], 8 car.)
- ma_20200614_161953_contrast.jpg plaque 1 : PC « ZFI6 » (Latine, boîte [304, 93, 439, 151], 4 car.) / téléphone « ZFI6 » (Latine, boîte [304, 93, 439, 151], 4 car.)
- ma_20200614_161954_contrast.jpg plaque 1 : PC « 4L14 » (Latine, boîte [255, 139, 414, 202], 4 car.) / téléphone « 4LK4 » (Latine, boîte [255, 139, 414, 202], 4 car.)
- ma_20200614_162641b_contrast.jpg plaque 1 : PC « 027089 » (Latine, boîte [289, 71, 324, 94], 6 car.) / téléphone « 027089 » (Latine, boîte [289, 71, 324, 94], 6 car.)
- ma_20200614_190921b_contrast.jpg plaque 1 : PC « 028|W|6 » (Maroc normale, boîte [232, 130, 330, 150], 7 car.) / téléphone « 028AW|6 » (Maroc normale, boîte [232, 130, 330, 150], 7 car.)
- ma_20200617_185301b_contrast.jpg plaque 1 : PC « 8700|AA1 » (Maroc normale, boîte [219, 221, 429, 254], 8 car.) / téléphone « 8700|AA1 » (Maroc normale, boîte [219, 221, 429, 254], 8 car.)
- ma_20200617_193624b_contrast.jpg plaque 1 : PC « 1850JIZ » (Latine, boîte [171, 303, 357, 328], 7 car.) / téléphone « 1850JIZ » (Latine, boîte [171, 303, 357, 328], 7 car.)
- ma_20200617_193945b_contrast.jpg plaque 1 : PC « SU81611 » (Latine, boîte [235, 175, 413, 209], 7 car.) / téléphone « 50816|A11 » (Maroc normale, boîte [235, 175, 413, 209], 8 car.)
- ma_20200618_095514b_contrast.jpg plaque 1 : PC « 12145D8 » (Maroc normale, boîte [298, 207, 457, 268], 7 car.) / téléphone « 127|D8 » (Maroc normale, boîte [298, 207, 457, 268], 6 car.)
- ma_20200618_101006b_contrast.jpg plaque 1 : PC « HIII2 » (Latine, boîte [374, 126, 470, 150], 5 car.) / téléphone « HIII2 » (Latine, boîte [374, 126, 470, 150], 5 car.)
- kg_Cars13.png plaque 1 : PC « 3JR216 » (Latine, boîte [191, 143, 243, 170], 6 car.) / téléphone « 43JR716 » (Latine, boîte [191, 143, 243, 170], 7 car.)
- kg_Cars138.png plaque 1 : PC « WWW5M41M08MM » (Latine, boîte [119, 222, 283, 253], 12 car.) / téléphone « WWW5M41M08MM » (Latine, boîte [119, 222, 283, 253], 12 car.)
- kg_Cars149.png plaque 1 : PC « M7YX6Z63 » (Latine, boîte [210, 182, 244, 202], 8 car.) / téléphone « 47YX6Z63 » (Latine, boîte [210, 182, 244, 202], 8 car.)
- kg_Cars151.png plaque 1 : PC « 03C80582 » (Latine, boîte [59, 140, 115, 165], 8 car.) / téléphone « D3C805W2 » (Latine, boîte [59, 140, 115, 165], 8 car.)
- kg_Cars154.png plaque 1 : PC « AIH18462 » (Latine, boîte [74, 203, 264, 266], 8 car.) / téléphone « AIH12462 » (Latine, boîte [74, 203, 264, 266], 8 car.)
- kg_Cars165.png plaque 1 : PC « TN21AU1153 » (Latine, boîte [217, 217, 289, 244], 10 car.) / téléphone « TN21AU1153 » (Latine, boîte [217, 217, 289, 244], 10 car.)
- kg_Cars170.png plaque 1 : PC « B5 » (Latine, boîte [310, 193, 351, 225], 2 car.) / téléphone « R5 » (Latine, boîte [310, 193, 351, 225], 2 car.)
- kg_Cars19.png plaque 2 : PC « J701IE » (Latine, boîte [156, 30, 225, 50], 6 car.) / téléphone « 170IJE » (Latine, boîte [156, 30, 225, 50], 6 car.)
- kg_Cars22.png plaque 1 : PC « YAMRAJ » (Latine, boîte [203, 103, 259, 118], 6 car.) / téléphone « YAMRAJ » (Latine, boîte [203, 103, 259, 118], 6 car.)
- kg_Cars241.png plaque 1 : PC « 5S4WJZ5 » (Latine, boîte [127, 137, 243, 200], 7 car.) / téléphone « 5S4WIZ5 » (Latine, boîte [127, 137, 243, 200], 7 car.)
- kg_Cars277.png plaque 1 : PC « B313MYSIOCKPNOIO » (Latine, boîte [18, 266, 161, 289], 16 car.) / téléphone « B313MYSIOCKPWOIO » (Latine, boîte [18, 266, 161, 289], 16 car.)
- kg_Cars277.png plaque 2 : PC « V09VDU » (Latine, boîte [48, 219, 70, 227], 6 car.) / téléphone « V09VPV » (Latine, boîte [48, 219, 70, 227], 6 car.)
- kg_Cars280.png plaque 1 : PC « 9R » (Latine, boîte [189, 182, 214, 195], 2 car.) / téléphone « 9R » (Latine, boîte [189, 182, 214, 195], 2 car.)
- kg_Cars319.png plaque 1 : PC « FALNYPJ » (Latine, boîte [168, 227, 232, 259], 7 car.) / téléphone « FALNYPJ » (Latine, boîte [168, 227, 232, 259], 7 car.)
- kg_Cars321.png plaque 1 : PC « OLOJ » (Latine, boîte [131, 234, 169, 246], 4 car.) / téléphone « OLOJ » (Latine, boîte [131, 234, 169, 246], 4 car.)
- kg_Cars322.png plaque 1 : PC « 1F4EFB5M » (Latine, boîte [268, 258, 348, 301], 8 car.) / téléphone « 1FEB5M » (Latine, boîte [268, 258, 348, 301], 6 car.)
- kg_Cars383.png plaque 1 : PC « YASLKM » (Latine, boîte [52, 217, 89, 228], 6 car.) / téléphone « YASLIM » (Latine, boîte [52, 217, 89, 228], 6 car.)
- kg_Cars390.png plaque 1 : PC « BWH » (Latine, boîte [2, 140, 49, 162], 3 car.) / téléphone « 8H4 » (Latine, boîte [2, 140, 49, 162], 3 car.)
- kg_Cars390.png plaque 2 : PC « 34 » (Latine, boîte [357, 115, 400, 138], 2 car.) / téléphone « 44 » (Latine, boîte [357, 115, 400, 138], 2 car.)
- kg_Cars423.png plaque 1 : PC « P3RVP » (Latine, boîte [164, 155, 284, 182], 5 car.) / téléphone « P3RVP » (Latine, boîte [164, 155, 284, 182], 5 car.)
- kg_Cars53.png plaque 1 : PC « CHIQQSEJ » (Latine, boîte [146, 188, 258, 213], 8 car.) / téléphone « CHIQQSEJ » (Latine, boîte [146, 188, 258, 213], 8 car.)
- kg_Cars54.png plaque 1 : PC « LITJ678 » (Latine, boîte [104, 64, 259, 123], 7 car.) / téléphone « LITE478 » (Latine, boîte [104, 64, 259, 123], 7 car.)
- hf_val_1393.jpg plaque 1 : PC « 51F63034 » (Latine, boîte [176, 119, 281, 151], 8 car.) / téléphone « 51F63034 » (Latine, boîte [176, 119, 281, 151], 8 car.)
- hf_val_1551.jpg plaque 1 : PC « 6JJI14476 » (Latine, boîte [222, 102, 294, 165], 9 car.) / téléphone « 6IBIU44Z6 » (Latine, boîte [222, 102, 294, 165], 9 car.)
- hf_val_929.jpg plaque 1 : PC « 61AZ22959 » (Latine, boîte [214, 203, 316, 233], 9 car.) / téléphone « 61AZ22959 » (Latine, boîte [214, 203, 316, 233], 9 car.)
- hf_val_1417.jpg plaque 1 : PC « EFI1759E75 » (Latine, boîte [262, 140, 309, 179], 10 car.) / téléphone « EFI1759H75 » (Latine, boîte [262, 140, 309, 179], 10 car.)
- hf_val_1472.jpg plaque 1 : PC « 60A35981 » (Latine, boîte [269, 161, 372, 191], 8 car.) / téléphone « 60A35981 » (Latine, boîte [269, 161, 372, 191], 8 car.)
- hf_val_1347.jpg plaque 1 : PC « 98IFO74773 » (Latine, boîte [257, 161, 319, 175], 10 car.) / téléphone « 98ZFO74773 » (Latine, boîte [257, 161, 319, 175], 10 car.)
- hf_val_902.jpg plaque 1 : PC « 573840 » (Latine, boîte [183, 82, 259, 149], 6 car.) / téléphone « 573840 » (Latine, boîte [183, 82, 259, 149], 6 car.)
- hf_val_654.jpg plaque 1 : PC « 5TFX59R81 » (Latine, boîte [215, 200, 318, 244], 9 car.) / téléphone « 5TF159R81 » (Latine, boîte [215, 200, 318, 244], 9 car.)
- hf_val_472.jpg plaque 1 : PC « 47FCWNBI » (Latine, boîte [286, 164, 323, 179], 8 car.) / téléphone « 4TFCWNBI » (Latine, boîte [286, 164, 323, 179], 8 car.)
- hf_val_419.jpg plaque 1 : PC « 51F4Z611Z » (Latine, boîte [200, 123, 308, 153], 9 car.) / téléphone « 51F4Z617Z » (Latine, boîte [200, 123, 308, 153], 9 car.)
- hf_val_254.jpg plaque 1 : PC « INEN » (Latine, boîte [249, 183, 351, 258], 4 car.) / téléphone « J » (Latine, boîte [249, 183, 351, 258], 1 car.)
- hf_val_889.jpg plaque 1 : PC « TI3FW » (Latine, boîte [85, 42, 179, 80], 5 car.) / téléphone « TN4FW » (Latine, boîte [85, 42, 179, 80], 5 car.)
- hf_val_855.jpg plaque 1 : PC « 5TFFO9881 » (Latine, boîte [173, 202, 263, 231], 9 car.) / téléphone « 5IFFO9881 » (Latine, boîte [173, 202, 263, 231], 9 car.)
- hf_val_762.jpg plaque 1 : PC « 51F22267 » (Latine, boîte [244, 175, 334, 201], 8 car.) / téléphone « 51F22261 » (Latine, boîte [244, 175, 334, 201], 8 car.)
- hf_val_373.jpg plaque 1 : PC « EI » (Latine, boîte [280, 132, 330, 158], 2 car.) / téléphone « EI » (Latine, boîte [280, 132, 330, 158], 2 car.)
- hf_val_1535.jpg plaque 1 : PC « 51625481 » (Latine, boîte [205, 197, 322, 233], 8 car.) / téléphone « 51G25481 » (Latine, boîte [205, 197, 322, 233], 8 car.)
- hf_val_807.jpg plaque 1 : PC « 5194819 » (Latine, boîte [161, 92, 232, 149], 7 car.) / téléphone « 5194819 » (Latine, boîte [161, 92, 232, 149], 7 car.)
- hf_val_292.jpg plaque 1 : PC « 5ZX6490 » (Latine, boîte [113, 110, 225, 166], 7 car.) / téléphone « SZY6490 » (Latine, boîte [113, 110, 225, 166], 7 car.)
- hf_val_1094.jpg plaque 1 : PC « 3517L1 » (Latine, boîte [273, 80, 341, 136], 6 car.) / téléphone « ZII357 » (Latine, boîte [273, 80, 341, 136], 6 car.)
- hf_val_313.jpg plaque 1 : PC « 414FIJI4 » (Latine, boîte [218, 205, 310, 234], 8 car.) / téléphone « 414FIJI4 » (Latine, boîte [218, 205, 310, 234], 8 car.)
- hf_val_537.jpg plaque 1 : PC « 59V158723 » (Latine, boîte [214, 171, 261, 198], 9 car.) / téléphone « 59V158723 » (Latine, boîte [214, 171, 261, 198], 9 car.)
- hf_val_947.jpg plaque 1 : PC « IV » (Latine, boîte [465, 215, 502, 235], 2 car.) / téléphone « IV » (Latine, boîte [465, 215, 502, 235], 2 car.)
- hf_val_1486.jpg plaque 1 : PC « S11Z59 » (Latine, boîte [213, 119, 252, 146], 6 car.) / téléphone « S11Z19 » (Latine, boîte [213, 119, 252, 146], 6 car.)
- hf_val_9.jpg plaque 1 : PC « E4IG61008 » (Latine, boîte [173, 134, 227, 149], 9 car.) / téléphone « 4DIG61008 » (Latine, boîte [173, 134, 227, 149], 9 car.)
- hf_val_140.jpg plaque 1 : PC « 79Z1T8599 » (Latine, boîte [241, 117, 287, 151], 9 car.) / téléphone « 79Z1T8539 » (Latine, boîte [241, 117, 287, 151], 9 car.)
- hf_val_584.jpg plaque 2 : PC « NENNN » (Latine, boîte [14, 256, 53, 281], 5 car.) / téléphone « NENN4 » (Latine, boîte [14, 256, 53, 281], 5 car.)
- hf_val_796.jpg plaque 1 : PC « 7569014 » (Latine, boîte [225, 135, 273, 166], 7 car.) / téléphone « 7569014 » (Latine, boîte [225, 135, 273, 166], 7 car.)
- hf_val_1743.jpg plaque 1 : PC « Z7281 » (Latine, boîte [213, 195, 284, 219], 5 car.) / téléphone « Z7281 » (Latine, boîte [213, 195, 284, 219], 5 car.)
- hf_val_1753.jpg plaque 1 : PC « 111 » (Latine, boîte [159, 115, 227, 175], 3 car.) / téléphone « 911 » (Latine, boîte [159, 115, 227, 175], 3 car.)
- hf_val_843.jpg plaque 1 : PC « 60A35981 » (Latine, boîte [240, 187, 356, 218], 8 car.) / téléphone « 60A35981 » (Latine, boîte [240, 187, 356, 218], 8 car.)
- hf_val_967.jpg plaque 1 : PC « IN2726 » (Latine, boîte [226, 247, 283, 274], 6 car.) / téléphone « TN2726 » (Latine, boîte [226, 247, 283, 274], 6 car.)
- hf_val_1241.jpg plaque 1 : PC « 51A05227 » (Latine, boîte [228, 72, 332, 108], 8 car.) / téléphone « 51A05227 » (Latine, boîte [228, 72, 332, 108], 8 car.)
- hf_val_1314.jpg plaque 1 : PC « E11IL461L » (Latine, boîte [227, 186, 328, 237], 9 car.) / téléphone « ENIIL461L » (Latine, boîte [227, 186, 328, 237], 9 car.)
- hf_val_607.jpg plaque 1 : PC « 51A8971Z » (Latine, boîte [92, 181, 184, 210], 8 car.) / téléphone « 51A8971Z » (Latine, boîte [92, 181, 184, 210], 8 car.)
