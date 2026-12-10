# LinkedIn / portfolio section

## Project title

Punjab GeoGuardian: watching Lahore's farmland turn into city with Sentinel-2 and machine learning

## Short post

For my AIRI Team PITB AI internship (Task 3), I built a GeoAI tool that compares satellite images from 2019 and 2025 and estimates how much farmland on the edge of Lahore has turned into built-up land.

On a 240 km² stretch around Raiwind Road, the model estimates about 6.1 km² of possible direct farmland-to-urban conversion. Another 12 km² of fields were bare all year in 2025, which looks like land being prepared for construction. Built-up area grew by about 8.6%.

What I learned most was the difference between a model that scores well on its own training data (81%) and one that holds up when you check it by hand (60-67% on 120 blind points). The error analysis taught me more than the accuracy number did.

## What I built

- A Python pipeline that pulls cloud-masked Sentinel-2 imagery and builds same-season composites for 2019 and 2025.
- NDVI and NDBI maps, plus a land-cover classification (Random Forest, compared with XGBoost and a simple rule-based baseline).
- Change detection with an NDVI check, area statistics, a transition matrix and 1 km hotspots.
- 160 manually checked validation points and 20 documented error cases.
- An interactive map and a Streamlit dashboard where anyone can draw an area anywhere in Pakistan and get the same 2019 vs 2025 analysis.

## Skills

- Remote sensing (Sentinel-2, NDVI, NDBI, cloud masking, radiometric normalisation)
- Python (rasterio, numpy, pandas, scikit-learn, XGBoost)
- Geospatial visualisation (Folium, matplotlib), Streamlit dashboards
- Accuracy assessment and honest error analysis

## Hashtags

#GeoAI #RemoteSensing #Sentinel2 #MachineLearning #Python #UrbanPlanning #Pakistan #PITB
