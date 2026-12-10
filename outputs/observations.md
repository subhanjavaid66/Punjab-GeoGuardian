## What I observed

- **Growth is concentrated in the north-west of the corridor.** The top three 1 km hotspots are all near 31.45 N, 74.18-74.23 E, and each holds 16-19 ha of estimated conversion. On the ground this matches new housing-scheme road grids and a new highway alignment cutting through fields.
- **Most new built-up land did not come straight from green fields.** About 13.3 km² of land that was already bare in 2019 became built-up, compared with about 6.1 km² of direct vegetation-to-built conversion. The usual sequence is: the field is levelled and left bare, then roads are laid, then houses come years later.
- **Another 12.1 km² of farmland was bare all year in 2025.** That is about twice the direct conversion. If the pattern above holds, much of this is the next wave of construction. I would watch these areas first.
- **The vegetation total barely changed (+0.8 km²).** This does not mean there was no loss. Farmland losses are offset by new parks, lawns, golf-course greens and fields brought back into crop, which is why the transitions matter more than the totals.
- **Model choice matters less than I expected.** Random Forest and XGBoost give almost the same conversion figure (6.11 vs 6.12 km²). The simple NDVI/NDBI rule gives almost three times as much (17.9 km²), because it treats bare soil as built-up.

## Limitations

- **Pixel size.** At 10 m, roads, narrow canals, small houses and tree-lined streets form mixed pixels. This is the main reason the manual accuracy (60-67%) is well below the 81% score on held-out training blocks.
- **Training labels come from ESA WorldCover 2021,** not from my own digitising. They are filtered for consistency, but they carry WorldCover's own errors, and one map year is used to train both dates.
- **The reference imagery is imperfect.** Esri Wayback release dates are publication dates; the actual capture can be older, and it is a different season from the composites.
- **I labelled the validation points myself.** That is 160 points interpreted by one person. A second interpreter, or field visits for a sample, would make the accuracy figures stronger.
- **Only two dates.** With only two dates, I cannot say when within 2019-2025 a change happened, or separate short-term clearing from permanent building.

## Improvements I would make next

- **Hand-label a few hundred training points per year in the AOI itself**, especially roads, white roofs, tree-covered housing and levelled plots. These are exactly the cases the model gets wrong.
- **Add texture and higher-resolution evidence.** GLCM texture on the NIR band would help, and so would a 2-3 m source such as PlanetScope where available. Both make the regular grid of roads and roofs visible even when the area is green.
- **Use the full time series instead of two snapshots.** A yearly or monthly NDVI/NDBI trajectory (e.g. LandTrendr or CCDC-style breakpoints) would show the "field to bare to built" sequence and date each change.
- **Train a small segmentation model (U-Net) on 10 m patches.** It can learn shapes (road lines, plot grids) that a pixel classifier ignores.
- **Turn the 60% change precision into a two-step workflow.** The model screens, then a person confirms each flagged patch in high-resolution imagery before it is reported.

## Recommendations for planners

- Use the hotspot map as a **screening list, not as evidence.** It shows where to look first, not what is legal or illegal.
- Repeat the analysis every year for the same season. The dashboard already lets anyone pick an area anywhere in Pakistan and re-run 2019 vs 2025 in a few minutes, so the same method can be applied to other districts.
- Pay special attention to **farmland that has become bare all year.** It is the earliest warning sign of conversion, appearing before any building does.
- Combine the satellite results with **land-record and approval data.** Only that combination can say whether a particular change was planned or not.
