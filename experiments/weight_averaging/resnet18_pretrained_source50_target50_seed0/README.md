# Pretrained ResNet-18 weight averaging

Exact Drive code snapshot; 50 images/class in both phases; 6 source models, 15 pair averages and 60 target adaptations. Source training: 10 fixed epochs. Target stopping: two-epoch 0.5-point plateau or 10 epochs. Convergence: first evaluated step reaching 95% of run best.

Checkpoints use Git LFS. Optimizer resume checkpoints remain in Drive. Figures are regenerated from saved accuracy curves, without retraining. The official-test subset is used for adaptive monitoring.
