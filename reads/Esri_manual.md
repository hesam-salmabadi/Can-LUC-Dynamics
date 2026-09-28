## Sentinel-2 10m Land Use/Land Cover Time Series

**Description**
This layer displays a global map of land use/land cover (LULC) derived from ESA Sentinel-2 imagery at 10m resolution. Each year is generated with [Impact Observatory’s deep learning AI land classification model](https://www.google.com/search?q=https://www.arcgis.com/home/item.html%3Fid%3Dcfcb7609de5f478eb7666240902d4d3d%23), trained using billions of human-labeled image pixels from the National Geographic Society. The global maps are produced by applying this model to the Sentinel-2 Level-2A image collection on Microsoft’s Planetary Computer, processing over 400,000 Earth observations per year. The algorithm generates LULC predictions for nine classes, described in detail below.

The year 2017 has a land cover class assigned for every pixel, but its class is based upon fewer images than the other years. The years 2018-2025 are based upon a more complete set of imagery. For this reason, the year 2017 may have less accurate land cover class assignments than the years 2018-2025.

**Key Properties**

* **Variable mapped:** Land use/land cover in 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025
* **Source Data Coordinate System:** Universal Transverse Mercator (UTM) WGS84
* **Service Coordinate System:** Web Mercator Auxiliary Sphere WGS84 (EPSG:3857)
* **Extent:** Global
* **Source imagery:** Sentinel-2 L2A
* **Cell Size:** 10-meters
* **Type:** Thematic
* **Attribution:** Esri, Impact Observatory
* **Analysis:** Optimized for analysis

### Class Definitions

| Value | Name | Description |
| --- | --- | --- |
| **1** | **Water** | Areas where water was predominantly present throughout the year; may not cover areas with sporadic or ephemeral water; contains little to no sparse vegetation, no rock outcrop nor built up features like docks; examples: rivers, ponds, lakes, oceans, flooded salt plains. |
| **2** | **Trees** | Any significant clustering of tall (~15 feet or higher) dense vegetation, typically with a closed or dense canopy; examples: wooded vegetation, clusters of dense tall vegetation within savannas, plantations, swamp or mangroves (dense/tall vegetation with ephemeral water or canopy too thick to detect water underneath). |
| **4** | **Flooded vegetation** | Areas of any type of vegetation with obvious intermixing of water throughout a majority of the year; seasonally flooded area that is a mix of grass/shrub/trees/bare ground; examples: flooded mangroves, emergent vegetation, rice paddies and other heavily irrigated and inundated agriculture. |
| **5** | **Crops** | Human planted/plotted cereals, grasses, and crops not at tree height; examples: corn, wheat, soy, fallow plots of structured land. |
| **7** | **Built Area** | Human made structures; major road and rail networks; large homogenous impervious surfaces including parking structures, office buildings and residential housing; examples: houses, dense villages / towns / cities, paved roads, asphalt. |
| **8** | **Bare ground** | Areas of rock or soil with very sparse to no vegetation for the entire year; large areas of sand and deserts with no to little vegetation; examples: exposed rock or soil, desert and sand dunes, dry salt flats/pans, dried lake beds, mines. |
| **9** | **Snow/Ice** | Large homogenous areas of permanent snow or ice, typically only in mountain areas or highest latitudes; examples: glaciers, permanent snowpack, snow fields. |
| **10** | **Clouds** | No land cover information due to persistent cloud cover. |
| **11** | **Rangeland** | Open areas covered in homogenous grasses with little to no taller vegetation; wild cereals and grasses with no obvious human plotting (i.e., not a plotted field); examples: natural meadows and fields with sparse to no tree cover, open savanna with few to no trees, parks/golf courses/lawns, pastures. Mix of small clusters of plants or single plants dispersed on a landscape that shows exposed soil or rock; scrub-filled clearings within dense forests that are clearly not taller than trees; examples: moderate to sparse cover of bushes, shrubs and tufts of grass, savannas with very sparse grasses, trees or other plants. |

> *NOTE:* Land use focus does not provide the spatial detail of a land cover map. As such, for the built area classification, yards, parks, and groves will appear as built area rather than trees or rangeland classes.

### Usage Information and Best Practices

**Processing Templates**

* This layer includes a number of preconfigured processing templates (raster function templates) to provide on-the-fly data rendering and class isolation for visualization and analysis.
* Each processing template includes labels and descriptions to characterize the intended usage. This may include for visualization, for analysis, or for both visualization and analysis.

**Visualization**

* The default rendering on this layer displays all classes.
* There are a number of on-the-fly renderings/processing templates designed specifically for data visualization.
* By default, the most recent year is displayed. To discover and isolate specific years for visualization in Map Viewer, try using the Image Collection Explorer.

**Analysis**

* In order to leverage the optimization for analysis, the capability must be enabled by your ArcGIS organization administrator.
* Optimized for analysis means this layer does not have size constraints for analysis and it is recommended for multisource analysis with other layers optimized for analysis.
* Prior to running analysis, users should always provide some form of data selection with either a layer filter (e.g. for a specific date range, cloud cover percent, mission, etc.) or by selecting specific images.
* Zonal Statistics is a common tool used for understanding the composition of a specified area by reporting the total estimates for each of the classes.

**General**

* If you are new to Sentinel-2 LULC, the Sentinel-2 Land Cover Explorer provides a good introductory user experience for working with this imagery layer.
* Global land use/land cover maps provide information on conservation planning, food security, and hydrologic modeling, among other things. This dataset can be used to visualize land use/land cover anywhere on Earth.

### Classification Process

These maps include Version 003 of the global Sentinel-2 land use/land cover data product. It is produced by a deep learning model trained using over five billion hand-labeled Sentinel-2 pixels, sampled from over 20,000 sites distributed across all major biomes of the world. The underlying deep learning model uses 6-bands of Sentinel-2 L2A surface reflectance data: visible blue, green, red, near infrared, and two shortwave infrared bands. To create the final map, the model is run on multiple dates of imagery throughout the year, and the outputs are composited into a final representative map for each year. The input Sentinel-2 L2A data was accessed via Microsoft’s Planetary Computer and scaled using Microsoft Azure Batch.

* **Citation:** Karra, Kontgis, et al. “Global land use/land cover with Sentinel-2 and deep learning.” IGARSS 2021-2021 IEEE International Geoscience and Remote Sensing Symposium. IEEE, 2021.
* **Acknowledgements:** Training data for this project makes use of the National Geographic Society Dynamic World training dataset, produced for the Dynamic World Project by National Geographic Society in partnership with Google and the World Resources Institute.

### Details & Image Properties

* **View count:** 2,372,651
* **Source:** Image service (Image Collection)
* **URL:** `[https://ic.imagery1.arcgis.com/arcgis/rest/services/Sentinel2_10m_LandCover/ImageServer](https://ic.imagery1.arcgis.com/arcgis/rest/services/Sentinel2_10m_LandCover/ImageServer)`
* **Source type:** Generic
* **Pixel type:** Unsigned Char
* **Number of bands:** 1
* **Cell size (X/Y):** 10 / 10 meters
* **Categories:** General Availability
* **Tags:** Sentinel-2, Land Cover, Land Use, land, use, cover, 10m, global, world, lulc, Time Series, AnalysisOptimized, Analysis, Optimized
* **Sharing:** Everyone (public)
* **Owner:** Esri (esri_imagery)