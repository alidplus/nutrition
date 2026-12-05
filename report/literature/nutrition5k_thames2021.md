# Literature note: Nutrition5k (Thames et al., CVPR 2021)

*Quin Thames, Arjun Karpur, Wade Norris, Fangting Xia, Liviu Panait, Tobias Weyand, Jack Sim. "Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food." arXiv:2103.03375v2.*
Read in full on 2026-12-02 (Asia/Tehran); numbers below were re-extracted from the PDF text on 2026-12-05 and checked for internal consistency.

## Why it matters for us
It is the only public dataset that pairs food images with **weighed portions** and **overhead depth**, so it shows how hard *portion
(= volume/mass) estimation* is compared with recognising food. Our v1 goal (food class + volume in mL from ordinary photos) is
exactly the portion-estimation sub-problem; our v2 (weight + nutrition) follows the paper's formulation.
Jargon: **MAE** = mean absolute error (average of |prediction - truth|); **%MAE** = MAE divided by the mean true value of the test set; **RGB-D** = colour image plus a depth (distance) map.

## Dataset (paper)
- ~5,000 dishes (>250 ingredients) from one Google campus cafeteria system, built **incrementally**: items were added one by one to a plate while a scale (+-1 g) and cameras recorded each step; nutrition computed from USDA FNDDS per-gram values x measured weight.
- Per scan: 4 side RGB videos (1920x1080, ~8 s, 30 degrees and 60 degrees below the horizon), 1 overhead RealSense D435 RGB-D image (depth unit 1e-4 m; camera-to-plane distance 35.9 cm, per-pixel area 5.957e-3 cm^2), weight, ingredient list. 3.5k dishes have overhead RGB-D.
- Test split = 10% of dishes, chosen so all incremental scans of one plate stay in one split (no leakage) - the same principle we apply with `dish_id`-grouped splits.
- Table 2 (whole dataset): mean calories 255 kcal, mass 215 g, fat 12.7 g, carbs 19.4 g, protein 18.0 g.
- Limitations stated: single cafeteria / mostly Western food; robot rig background and few viewing distances could leak size cues.

## Methods (paper)
- Backbone: InceptionV2 (256x256 input, centre crop), RMSProp (lr 1e-4), pre-trained on JFT-300M; multi-task MAE loss over calories, macronutrients (fat, carb, protein) and optionally mass; shared FC layers (2 x 4096) then task heads.
- **Portion-independent** model: predicts per-gram values; multiplied by ground-truth mass for comparison.
- **Direct** model: predicts absolute calories / macros / mass from 2D image.
- **Depth as 4th channel**, and **Volume scalar**: volume from the overhead depth map (sum of per-pixel volumes over food pixels, food/background mask from a segmentation model, following Ando et al.) concatenated to InceptionV3 features for mass regression; combined with the per-gram model for end-to-end calories.
- Human baseline: 10 test images, 16 amateurs + 4 nutritionists estimated ingredient masses by eye.

## Results: Table 3 (MAE / %MAE on Nutri-Test; calories in kcal, others in g)
| Method | Calories | Mass | Fat | Carb | Protein |
|---|---|---|---|---|---|
| Baseline (always predict mean) | 150.8 / 60.2% | 124.6 / 58.5% | 8.2 / 67.6% | 12.5 / 62.1% | 10.5 / 62.1% |
| 2D portion-independent (per gram; uses GT mass) | 24.1 / 9.5% | - | 2.3 / 18.3% | 2.7 / 13.9% | 2.2 / 12.0% |
| 2D direct prediction | 70.6 / 26.1% | 40.4 / 18.8% | 5.0 / 34.2% | 6.1 / 31.9% | 5.5 / 29.5% |
| Depth as 4th channel | 47.6 / 18.8% | 40.7 / 18.9% | 2.27 / 18.1% | 4.6 / 23.8% | 3.7 / 20.9% |
| Volume scalar (end-to-end) | 41.3 / 16.5% | 29.4 / 13.7% | 3.0 / 25.5% | 4.5 / 22.0% | 5.2 / 31.1% |

Aggregate macronutrient %MAE quoted in the text (31.9, 20.9, 26.2 for direct / depth-4th-channel / volume; 14.7 for per-gram) equals the mean of the three macro %MAEs in the table (we verified this), which confirms the table was read correctly.
Table 4 (mass only): image-only 38.1 g / 29.5%; image + volume 29.4 g / 13.7%.
Human study: mean % mass error 53% (non-nutritionists) and 41% (nutritionists).

## Observations / caveats for our report
1. Portion estimation is the bottleneck: calories error rises from 9.5% (per gram, mass known) to 26.1% (direct); overhead depth lowers it to 16.5%.
2. Internal inconsistency to keep in mind: Table 4's image-only mass error (29.5%) differs from Table 3's 2D direct mass error (18.8%), and the text of section 4.5 mentions "18.7%". We do not know the reason; compare against Table 3 numbers and flag this when citing.
3. Table 1 lists 5,066 "unique" dishes, while the released `dish_ids_all.txt` contains 5,006 ids (checked by our audit). Possibly a typo; we use 5,006.
4. Our overhead test subset (507 dishes, `depth_test_ids`) is not necessarily the paper's Nutri-Test, so mean-baseline numbers differ slightly (see `datasets/nutrition5k.md`).
5. Their calorie MAE 16.5% is the number to beat only for *generic Western food with depth*; our v1 is a narrow 4-food domain with measured volume, so absolute comparisons are not apples-to-apples.
