import torch
import torch.nn.functional as F
import math

# load modules
from eggroll_sequence_model import EggrollSequenceTrainer, get_regression_batch

trainer = EggrollSequenceTrainer(
    in_dim=1, 
    hidden_dim=32, 
    out_dim=1, 
    population_size=128,
    learning_rate=0.01,
    sigma=0.05
)

B, T = 128, 40

print("Evaluating ICL sequence regression task...")
# Pretraining
for step in range(100):
    x, targets = get_regression_batch(B, T, device=trainer.device)
    c_loss, p_avg, p_best = trainer.train_step(x, targets)
    if step % 20 == 0:
        print(f"Step {step:03d} | Center MSE: {c_loss:.6f} | Pop Avg MSE: {p_avg:.6f} | Best Pop Member MSE: {p_best:.6f}")

# Testing Inference
with torch.no_grad():
    x_test, targets_test = get_regression_batch(1, T, device=trainer.device)
    h_center = trainer.reservoir(x_test)
    preds = trainer.readout(h_center)
    
print(f"Inputs:\n{x_test[0, :, 0].cpu().numpy().round(3)}")
print(f"Predictions:\n{preds[0, :, 0].cpu().numpy().round(3)}")
print(f"Targets:\n{targets_test[0, :, 0].cpu().numpy().round(3)}")
