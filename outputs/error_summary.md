## What the mistakes have in common

When I sorted the wrong points into groups, four patterns explained almost all of them.

- **Roads and thin features are lost (the biggest group).** A road is one or two Sentinel-2 pixels wide. The 10 m pixel mixes asphalt with the dusty verge, and then the 3x3 majority filter removes it. 12 of the 31 missed built-up points are roads.
- **Built-up areas with trees look like vegetation.** Older colonies, villages and housing schemes with planted streets have enough leaf cover that NDVI wins. This is why built-up recall is only about 53-54% while built-up precision is 85-95%. When the model says "built-up" it is almost always right, but it misses a lot of built-up land. So the built-up areas in this report are best read as a **lower estimate**.
- **Dry bare soil and concrete look alike in SWIR.** Levelled plots in new schemes have high NDBI. Some get called built-up, and some new roads get called bare. This is the known weakness of NDBI.
- **The season and date do not line up exactly.** The composites are from February-March, but the Wayback reference images are from December. A field can be green in March and fallow in December. Some of my "errors" are really the reference image and the composite showing different moments of the same year.

For the change map, precision is 0.60 and recall 0.92. So the model finds most real farmland-to-urban conversions, but about 4 in 10 of the points it flags were not farmland in 2019. They were greenery inside existing built-up areas, or green verges. I kept the wording "possible conversion" in the report for this reason. Each flagged patch should be checked on the ground or in high-resolution imagery before anyone acts on it.
