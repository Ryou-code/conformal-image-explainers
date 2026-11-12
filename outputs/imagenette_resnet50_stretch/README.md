# Stretch ResNet50 checkpoint

Download `imagenette-stretch-model-v1.zip` from:
https://github.com/Ryou-code/conformal-image-explainers/releases/tag/imagenette-stretch-model-v1

Extract `best.pt` into this directory. GitHub does not store the 189 MB checkpoint as a regular Git file. The Release is private and requires repository access.

Use the root README for exact preprocessing, split and execution commands. `config.json` here uses portable paths; the bundled/checkpoint config retains original historical path strings. The model is the original stretch classifier, not crop, random-init, no-smoothing or init-v1 ablations.
