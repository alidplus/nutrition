# Dataset card: v1 samples (Ali's own Iranian-food dataset) - PENDING

**Status (2026-12-05):** the full dataset (>3,000 photos) has **not been received**. Only two sample triplets exist, kept in `/run/media/ali/STORAGE/nutrition/samples/`. **Everything about this dataset is private to Ali: photos, masks and labels must never be committed to git or published.** Only aggregate statistics and this card are in the repository.

## Planned content (as stated by Ali, 2026-12-02)
- 4 foods: `polo` (پلو), `ghormeh` (قورمه), `gheymeh` (قیمه), `estamboli` (استانبولی).
- 6 plate types = 3 colours x 2 plate types (exact colour/type names unknown yet; placeholders `color1_type1` ... `color3_type2` in `ml/configs/v1.yaml`).
- >3,000 samples "with measured volume and specified food names", captured from many sides, conditions and angles.
- Inference must work with a single photo and with several photos of the same dish.
- Later versions will add weight and nutrition labels.

## Format observed in the two samples
(`data/samples_inventory.csv`, `data/mask_gray_histogram.csv`, `data/mask_relation.csv`; script `ml/scripts/report/v1_samples_card.py`)

| file | size | notes |
|---|---|---|
| `sampleN.jpg` | 1152x864 px, JPEG, RGB (85-101 KB) | photo of a plate of Ghormeh Sabzi (as seen by the assistant on 2026-12-02); sample1 = oblique/side view, sample2 = top-down view |
| `sampleN-dish-mask.jpg` | 1152x864, JPEG stored as 3 channels | silhouette of the whole plate (food included) |
| `sampleN-food-mask.jpg` | 1152x864, JPEG stored as 3 channels | food only |

- The masks are **JPEG-compressed "binary" images**: 195-236 distinct grey values per mask; >99.8% of pixels are at the extremes but 537-1,418 pixels per mask are intermediate (21-234) artefacts -> always **threshold at > 127** (`figures/mask_gray_histogram.png`).
- Each mask has exactly **1 connected component**; **food is inside the dish mask for 100% of its pixels** in both samples.
- Foreground fraction (pixels > 127 / image): dish mask 0.327 (sample1) and 0.125 (sample2); food mask 0.135 and 0.048.
- The two samples appear to be two angles of the same dish. Volume and food-name labels are **not** in the sample files; they will come from the manifest.

## Expected manifest schema (one row per photo) - `data/expected_manifest_schema.csv`
`dish_id` (one physical plate; photos of the same plate share it; split unit), `image_path`, `dish_mask_path`, `food_mask_path`, `food_class`, `plate_type`, `volume_ml` (> 0, constant per dish). Validation and dish-grouped train/val/test splitting: `ml/src/nutrition_ml/data/dataset.py`.

## To fill in when the dataset arrives
Number of photos/dishes/photos per dish; class and plate distribution (charts + CSV); volume distribution (mL) per food; measurement method and its error; camera angles and conditions; image sizes; mask quality audit; train/val/test counts; known issues; licence/consent.

Private gallery of the photos (not committed): `report/private/datasets_v1_samples/figures/samples_gallery_PRIVATE.png`.
