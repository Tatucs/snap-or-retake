# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference run | | `configs/reference.yaml` | 0.1788 | 0.1821 | 0.2236 | 0.1745 | 0.1958 | yes |
| 1 | reference with lr=1e-3 | 2e-3 may be too high: a lower LR might give a more stable training | `configs/reference_lr1e-3.yaml` | 0.1791 | 0.1890 | 0.2340 | 0.1821 | 0.1993 | no |
| 2 | stem stride 4 → 2 | stride 2 keeps twice the resolution compared to stride 4, so the model could derive more information from it | `configs/reference_stride2.yaml` | 0.1718 | 0.1777 | 0.2213 | 0.1770 | 0.1902 | yes |
| 3 | stride 2 + doubled widths [8,16,32,64] → [16,32,64,128] | the same number of parameters might be too few to use the extra detail from stride 2; more channels give more capacity | `configs/reference_doubled_widths.yaml` | 0.1724 | 0.1761 | 0.2383 | 0.1724 | 0.1947 | no |
| 4 | stride 2 + extra block [8,16,32,64] → [8,16,32,64,128] | stride 2 made the model see smaller regions; one more block makes them bigger again | `configs/reference_stride2_5blocks.yaml` | 0.1637 | 0.1715 | 0.2220 | 0.1637 | 0.1840 | yes |
| 5 | ResNet18 architecture | the data is too small to learn good features from scratch; a pretrained network already learnt general features; fine-tuning it should lead to better performance then training a model from scratch; lr chosen with lr range test (minimum 5.3e-4 / 3 = 1.8e-4) | `configs/resnet18.yaml` | 0.1339 | 0.1329 | 0.1408 | 0.1270 | 0.1337 | yes |
| 6 | ResNet18, image size 768 → 1024 | with more input resolution the network gets more information, so it could extract more infromation from it; it might help with edge cases; same lr 1.8e-4, effective batch 32 (micro-batch 8 × 4 gradient accumulation) | `configs/resnet18_1024.yaml` | 0.1259 | 0.1335 | 0.1444 | 0.1228 | 0.1320 | yes |
| 7 | backbone lr 1.8e-4 → 6e-5 (head stays 1.8e-4) | validation jumped around while the lr was at its peak, it might be too high for fine-tuning the pretrained backbone; a lower lr for fine-tuning the backbone aligns with what we learnt in Lecture 6; the backbone should adapt without drifting far from its pretrained features | `configs/resnet18_1024_bblr.yaml` | 0.1302 | 0.1423 | 0.1456 | 0.1318 | 0.1376 | no |
| 8 | step 6 with epochs 12 → 18 | in step 6 the validation RMSE was still falling at epochs 10–12 on 3 of 4 folds; a longer cosine also spends more steps at a low lr, where the mid-training jumps settle | `configs/resnet18_1024_ep18.yaml` | 0.1249 | 0.1417 | 0.1431 | 0.1252 | 0.1337 | no |
| 9 | step 6 with head dropout 0.0 → 0.2 | train RMSE ~0.07 vs validation ~0.13, and 18 epochs only widened the gap (step 8): the model overfits, so it needs regularisation, not more training | `configs/resnet18_1024_drop02.yaml` | 0.1255 | 0.1385 | 0.1379 | 0.1296 | 0.1329 | no |
| 10 | step 6 with BatchNorm micro-batch 8 → 16 |  With gradient accumulation, BatchNorm computes its statistics on each micro-batch, not on the effective batch. Step 6's micro-batch of 8 (needed to fit 1024 px) gives noisy statistics, so 16 should normalise more steadily. | `configs/resnet18_1024_gc.yaml` | 0.1218 | 0.1451 | 0.1510 | 0.1255 | 0.1363 | no |
| 11 | step 10 with batch 32 → 64 | a larger batch averages the gradient over more photos, so the update is less noisy and the mid-training validation jumps should shrink; lr from a new range test at batch 64 (2.2e-4) | `configs/resnet18_64b.yaml` | 0.1295 | 0.1417 | 0.1568 | 0.1328 | 0.1412 | no |
| 12 | step 6 with ResNet18 → ConvNeXt-Tiny | ResNet18 overfits and its BatchNorm depends on the micro-batch size; ConvNeXt uses LayerNorm, so micro-batching is exact, and it is a stronger, more modern pretrained backbone; same lr 1.8e-4, effective batch 32 | `configs/convnext_tiny_1024.yaml` | 0.1288 | 0.1156 | 0.1292 | 0.1151 | 0.1224 | yes |
| 13 | drop path 0.0 → 0.1 | randomly skipping residual blocks regularises the network without touching the images, this can reduce overfitting | `configs/convnext_tiny_dp01.yaml` | 0.1246 | 0.1208 | 0.1193 | 0.1138 | 0.1191 | yes |
| 14 | ConvNeXt-Tiny → ConvNeXt V2-Tiny | the added Global Response Normalisation, the pretraining and fine-tuning on ImageNet-22k and -1k might lead to better generalisation and overall performance | `configs/convnext_v2_dp01.yaml` | 0.1284 | 0.1153 | 0.1372 | 0.1202 | 0.1263 | no |
| 15 | step 13 with lr 1.8e-4 → 3.1e-4 | the ConvNeXt range test gives 3.1e-4; the training curves at 1.8e-4 were smooth, so there is room for a larger step size | `configs/convnext_tiny_lr3.1e-04.yaml` | 0.1244 | 0.1190 | 0.1253 | 0.1162 | 0.1212 | no |
| 16 | step 13 with head lr 1.8e-4 → 1.8e-3 (backbone stays 1.8e-4) | the head is a new, randomly initialised Linear layer, so it can take larger steps than the pretrained backbone; step 15 showed that raising the lr for the whole network hurts and step 7 showed that decreasing the backbone lr hurts, too; so now the head gets the higher rate | `configs/convnext_tiny_headlr1.8e-03.yaml` | 0.1187 | 0.1133 | 0.1185 | 0.1159 | 0.1168 | yes |
| 17 | step 13 with grey → RGB input | the backbone was pretrained on RGB images, so the original 3-channel stem can be used as it is instead of summing its weights to one channel; colour may also show shadows and colour casts | `configs/convnext_tiny_rgb.yaml` | 0.1213 | 0.1205 | 0.1225 | 0.1124 | 0.1188 | no (for now) |
| 18 | step 13 with avg + max pooling → attention pooling | the text that the OCR loses is often in a small part of the page; attention pooling can learn which positions matter instead of weighting all of them equally | `configs/convnext_tiny_attnpool.yaml` | 0.1050 | 0.1160 | 0.1453 | 0.1161 | 0.1233 | no |
| 19 | step 13 with weight EMA 0.99 | averaging the weights over the last ~100 steps smooths out the jumps of the final epochs, so the saved model should generalise better | `configs/convnext_tiny_ema.yaml` | 0.1247 | 0.1209 | 0.1195 | 0.1137 | 0.1191 | no (for now) |
| 20 | step 13 with drop path 0.1 → 0.2 | step 13 still overfits (train ~0.05 vs validation ~0.12), and drop path 0.1 already helped, so stronger stochastic depth should regularise further | `configs/convnext_tiny_dp02.yaml` | 0.1187 | 0.1166 | 0.1251 | 0.1105 | 0.1178 | no (for now) |
| 21 | step 16 with drop path 0.1 → 0.2 | step 20 tried this on step 13 and came close (0.1178 vs 0.1191); with the higher head lr the model fits the training folds faster, so it may need the stronger regularisation now | `configs/convnext_tiny_headlr_dp02.yaml` | 0.1245 | 0.1134 | 0.1181 | 0.1133 | 0.1172 | no |
| 22 | step 16 with avg + max → avg + max + attention pooling | step 18 replaced avg + max with attention and was very uneven across folds (0.1050 to 0.1453); keeping avg + max and adding the attention branch next to it lets the model weight the few positions where text is lost without losing the global summary; the attention conv trains at the head lr | `configs/convnext_tiny_headlr_avgmaxattn.yaml` | 0.1221 | 0.1111 | 0.1123 | 0.1094 | 0.1134 | yes |
| 23 | step 16 with layer-wise lr decay 0.75 | the early stages hold generic edge and texture features that should barely move, the late stages need to adapt more; decaying the lr by 0.75 per stage (stage 4 at 1.8e-4, stem at 1.8e-4 × 0.75⁴) does that instead of one lr for the whole backbone | `configs/convnext_tiny_headlr_llrd.yaml` | 0.1181 | 0.1151 | 0.1155 | 0.1117 | 0.1148 | no (for now) |
| 24 | step 16 with ImageNet-1k → ImageNet-22k pretrained weights (timm `convnext_tiny.fb_in22k_ft_in1k`) | the same architecture pretrained on 14M images of 22k classes should have more general features, which could transfer better to document photos than plain ImageNet-1k | `configs/convnext_tiny_headlr_in22k.yaml` | 0.1287 | 0.1163 | 0.1201 | 0.1116 | 0.1188 | no |
| — | step 22 rerun on another PC (RTX 4080 SUPER) | GPU kernels are not bit-identical across machines, so the same config lands slightly differently (0.1137 vs 0.1134) | `configs/convnext_tiny_headlr_avgmaxattn.yaml` | 0.1192 | 0.1143 | 0.1126 | 0.1106 | 0.1137 | — |
| 25 | step 22 with layer-wise lr decay 0.75 | step 23 tried this on step 16 and improved it (0.1168 → 0.1148), but step 22 was better still; the stronger pooling head of step 22 and keeping the early, generic stages close to their pretrained weights should add up | `configs/convnext_tiny_avgmaxattn_llrd.yaml` | 0.1181 | 0.1137 | 0.1100 | 0.1076 | 0.1117 | yes |
| 26 | step 22 with up-down mirror | the mirror and shift augmentations already help; an upside-down page has exactly the same quality as the original, so this doubles the augmented views without touching what the label measures | `configs/convnext_tiny_avgmaxattn_vflip.yaml` | 0.1247 | 0.1150 | 0.1148 | 0.1062 | 0.1144 | no |
| 27 | step 22 with head dropout 0.0 → 0.3 | the avg + max + attention vector is 2304-d and feeds one Linear layer at the high head lr; dropout on it might help overfitting and increase the performance | `configs/convnext_tiny_avgmaxattn_drop03.yaml` | 0.1150 | 0.1114 | 0.1195 | 0.1119 | 0.1147 | no |
| 28 | step 22 with weight decay 0.05 → 0.01 | AdamW decay pulls the weights toward 0, not toward the pretrained weights (Lab 6), so for fine-tuning a weaker decay should keep more of the pretrained features | `configs/convnext_tiny_avgmaxattn_wd001.yaml` | 0.1227 | 0.1119 | 0.1110 | 0.1083 | 0.1129 | no (for now) |
| 29 | step 22 with weight decay 0.05 → 0.2 | the opposite direction of step 28: the model still overfits, and a stronger decay might help it | `configs/convnext_tiny_avgmaxattn_wd02.yaml` | 0.1227 | 0.1146 | 0.1126 | 0.1113 | 0.1148 | no |


**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.