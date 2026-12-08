# Domain language

Terms shared by the footprint and solar PV work. Use them consistently in code, plots, and results.

## Building footprints

**Reference footprint**: A building outline from the reference annotations used for training or comparison.

**Predicted footprint**: A building outline recovered from model predictions. An individual outline may represent more than one building if adjoining predictions merge.

**Footprint mask**: A pixel-grid representation of building foreground and background. Unobserved or unusable pixels are nodata, separate from labelled background.

**Spatial holdout**: Labelled geographic groups kept out of fitting and model selection to evaluate final performance on unseen areas.

## Solar PV screening

**Usable-area fraction**: The assumed share of a footprint area that can contribute to panel area in a screening scenario.

**Installable capacity**: The screening estimate of rated PV power, measured in kilowatt-peak (kWp). _Avoid_: using kWh for capacity.

**Annual generation**: The screening estimate of electrical energy generated over a year, measured in kWh/year.

**Screening scenario**: One set of explicit assumptions for estimating capacity and generation. Low, central, and high scenarios describe sensitivity to assumptions. _Avoid_: confidence interval.
