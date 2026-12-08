import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Import existing EGGROLL components
from eggroll_demo import (
    Rank1NoiseGenerator,
    NoiseConfig,
    FitnessShaper,
    AntitheticShaper,
    EGGROLLUpdater,
    UpdateConfig
)

def parallel_prefix_scan(a: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """
    Parallel Prefix Scan (Associative Scan) for a purely linear recurrent layer.
    Computes h_t = a * h_{t-1} + u_t
    a: (..., hidden_dim) where a is broadcastable over batch and sequence 
    u: (..., seq_len, hidden_dim)
    """
    T = u.size(-2)
    h = u
    
    # O(log T) parallel scan loop
    steps = int(math.ceil(math.log2(T)))
    for i in range(steps):
        shift = 1 << i
        a_shift = (a ** shift)
        
        # shift right by `shift` steps (pad left)
        shifted_h = h[..., :-shift, :]
        padded_shifted_h = F.pad(shifted_h, (0, 0, shift, 0))
        
        # out of place update for autograd
        h = a_shift * padded_shifted_h + h
        
    return h


class LinearReservoir(nn.Module):
    """
    1. Module: Linear Reservoir (Time-Mixing)
    Purely linear recurrent layer. Forward pass implemented using parallel prefix scan.
    Input/Output: (batch_size, sequence_length, hidden_dim)
    """
    def __init__(self, hidden_dim: int, in_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Base input projection
        self.W_in = nn.Parameter(torch.randn(hidden_dim, in_dim) / math.sqrt(in_dim))
        # Constant diagonal for recurrent transitions
        self.a = nn.Parameter(torch.ones(hidden_dim) * 0.9) # stable init
        
    def forward(self, x):
        # x: (B, T, in_dim)
        u = F.linear(x, self.W_in) # u_t = W_in @ x_t -> (B, T, hidden_dim)
        return parallel_prefix_scan(self.a, u)


class NonLinearReadout(nn.Module):
    """
    2. Module: Non-Linear Readout (Channel-Mixing)
    FFN applied over the channel dimension independently for each timestep.
    Input: (B, T, hidden_dim) -> Output: (B, T, vocab_size)
    """
    def __init__(self, hidden_dim: int, vocab_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, vocab_size)
        )
        
    def forward(self, x):
        return self.net(x)


class VectorizedScorer:
    """
    4a. Module: Vectorized Scorer (Linear Phase)
    """
    def evaluate_reservoir(self, reservoir: LinearReservoir, x: torch.Tensor, A_pert: torch.Tensor, B_pert: torch.Tensor, sigma: float):
        """
        Folds the population perturbations into the linear operations.
        Broadcasts batch and population dimensions through parallel prefix scan.
        Returns state shape: (P, B, T, hidden_dim)
        
        args:
            x: (B, T, in_dim)
            A_pert: (M, hidden_dim) 
            B_pert: (M, in_dim)
            sigma: perturbation scaling
        """
        M = A_pert.shape[0]
        B, T, in_dim = x.shape
        H = reservoir.W_in.shape[0]
        
        # Base operation: u_base = x @ W_in.T
        u_base = F.linear(x, reservoir.W_in) # (B, T, H)
        
        # We need perturbations P such that P_i = sigma * A_i @ B_i^T
        # B_pert matches x in the input dimension
        # B_pert: (M, in_dim) -> x @ B_pert.T produces (B, T, M)
        z = F.linear(x, B_pert) # (B, T, M)
        
        # Multiply by A_pert to get H dim
        # z: (B, T, M), A_pert: (M, H) -> (B, T, M, H) is hard.
        # Alternatively: we want delta_u for each M: sum_in x_in * (A_out * B_in)
        # delta_u_m = A_m * (x @ B_m)
        # Expand out:
        z_expanded = z.unsqueeze(-1) # (B, T, M, 1)
        A_expanded = A_pert.view(1, 1, M, H)
        
        delta_u = z_expanded * A_expanded # (B, T, M, H)
        
        # Reorder to (M, B, T, H)
        delta_u = delta_u.permute(2, 0, 1, 3)
        delta_u = delta_u * sigma
        
        # Combine Pos and Neg candidates for antithetic evaluation
        u_full_pos = u_base.unsqueeze(0) + delta_u
        u_full_neg = u_base.unsqueeze(0) - delta_u
        
        # Concatenate M positive and M negative perturbations
        u_full = torch.cat([u_full_pos, u_full_neg], dim=0) # (2M, B, T, H)
        
        # Evaluate states with parallel prefix scan
        h = parallel_prefix_scan(reservoir.a, u_full)
        
        return h


class BatchedScorer:
    """
    4b. Module: Batched Scorer (Non-Linear Phase)
    """
    def __init__(self, readout: NonLinearReadout, loss_fn):
        self.readout = readout
        self.loss_fn = loss_fn # should be initialized with reduction='none'
        
    def evaluate_readout(self, h: torch.Tensor, targets: torch.Tensor):
        """
        Reshapes incoming tensor by flattening population and batch dimensions.
        Predicts, computes loss across flattened batch, and reshapes resulting losses.
        
        args:
            h: (P, B, T, H)
            targets: (B, T, out_dim)
        Returns:
            losses: (P,)
        """
        P, B, T, H = h.shape
        
        # Flatten P and B => (P * B, T, H)
        h_flat = h.view(P * B, T, H)
        
        # Forward pass through readout
        preds_flat = self.readout(h_flat) # (P * B, T, out_dim)
        
        # Flatten for loss evaluation
        preds_2d = preds_flat.view(-1, preds_flat.size(-1)) # (P * B * T, out_dim)
        
        # Expand targets for population and flatten
        # targets: (B, T, out_dim) -> expand to (P, B, T, out_dim) -> view to (P * B * T, out_dim)
        targets_flat = targets.unsqueeze(0).expand(P, B, T, targets.shape[-1]).reshape(-1, targets.shape[-1])
        
        # Calculate loss (no reduction)
        loss_flat = self.loss_fn(preds_2d, targets_flat) # (P * B * T, out_dim)
        
        # Reshape to calculate fitness per population member; mean over all elements per member
        loss_per_pop = loss_flat.view(P, B * T * targets.shape[-1]).mean(dim=1) # (P,)
        
        return loss_per_pop


class EggrollSequenceTrainer:
    """
    5. Module: Evolution Training Loop using eggroll_demo implementations
    """
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, 
                 population_size: int = 128, learning_rate: float = 0.05, sigma: float = 0.02):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize base weights
        self.reservoir = LinearReservoir(hidden_dim, in_dim).to(self.device)
        self.readout = NonLinearReadout(hidden_dim, out_dim).to(self.device)
        
        # EGGROLL Components from existing implementation
        noise_cfg = NoiseConfig(population_size=population_size, sigma=sigma)
        self.noise_gen = Rank1NoiseGenerator(noise_cfg, output_size=hidden_dim, input_size=in_dim, device=self.device)
        
        self.fitness_shaper = FitnessShaper()
        self.antithetic_shaper = AntitheticShaper()
        
        update_cfg = UpdateConfig(learning_rate=learning_rate, weight_decay=1e-4) # match eggroll standard
        self.updater = EGGROLLUpdater(update_cfg)
        
        # Models
        self.vectorized_scorer = VectorizedScorer()
        self.batched_scorer = BatchedScorer(self.readout, nn.MSELoss(reduction='none'))
        
        self.sigma = sigma
        
        # For simplicity, optimize Readout via standard adam optimizer, 
        # while using EGGROLL on the reservoir
        self.readout_opt = torch.optim.Adam(self.readout.parameters(), lr=1e-3)
        self.reservoir_opt = torch.optim.Adam([self.reservoir.a], lr=1e-3) # optimize `a` with Adam
        
    def train_step(self, x: torch.Tensor, targets: torch.Tensor):
        x = x.to(self.device)
        targets = targets.to(self.device)
        
        # Step 1: Generate a population of low-rank perturbations (A, B)
        # A: (M, H), B: (M, in_dim)
        A, B = self.noise_gen.sample()
        
        # Step 2: Execute Vectorized Scorer on Linear Reservoir
        # Computes linearly mixed states for all members simultaneously
        h = self.vectorized_scorer.evaluate_reservoir(self.reservoir, x, A, B, self.sigma)
        
        # Step 3: Pass output states to Batched Scorer to compute non-linear readout and fitness (losses)
        losses = self.batched_scorer.evaluate_readout(h, targets)
        
        # Step 4: Aggregate perturbations weighted by their fitness scores to update base model
        # Fitness is conceptually negative loss.
        fitness = -losses
        
        # Use existing implementations for shaping fitness!
        shaped_fitness_ranks = self.fitness_shaper.rank_transform(fitness)
        shaped_fitness_combined = self.antithetic_shaper(shaped_fitness_ranks)
        
        # Use existing implementation to apply update directly!
        with torch.no_grad():
            self.reservoir.W_in.data = self.updater.apply_update(
                self.reservoir.W_in.data, A, B, shaped_fitness_combined
            )
            
        # Optional: Train the remaining components using the "center" population member
        # (This aligns the non-linear readout to the updated base state W_in)
        h_center = self.reservoir(x) # (Batch, T, H)
        preds_center = self.readout(h_center)
        loss_center = F.mse_loss(preds_center, targets)
        
        self.readout_opt.zero_grad()
        self.reservoir_opt.zero_grad()
        loss_center.backward()
        self.readout_opt.step()
        self.reservoir_opt.step()
        
        return loss_center.item(), losses.mean().item(), losses.min().item()

def get_regression_batch(batch_size=16, seq_len=20, device="cpu"):
    """
    Generates a batch of sequence learning tasks.
    Each sequence maps from index t -> t * slope + start
    We input (curr_val, 0) and aim to predict (next_val).
    Actually, to match the typical Hebbian demo: we show `current` and predict `current`.
    Let's encode `x_t = current_value`, `y_t = current_value`.
    Wait, in `eggroll_hebb`, `inputs.append(curr); curr += slope; targets.append(curr)`.
    We want to predict the next value in the sequence based on history!
    """
    slopes = (torch.rand(batch_size, 1, 1, device=device) - 0.5) * 0.5
    starts = torch.rand(batch_size, 1, 1, device=device)
    
    # Range [0, seq_len-1]
    t = torch.arange(seq_len, dtype=torch.float, device=device).view(1, seq_len, 1)
    t = t.expand(batch_size, seq_len, 1)
    
    inputs = starts + t * slopes
    targets = starts + (t + 1) * slopes
    
    return inputs, targets

# Example testing snippet
if __name__ == "__main__":
    B, T, IN_DIM = 128, 30, 1
    OUT_DIM, HIDDEN = 1, 64
    POPULATION = 128
    
    trainer = EggrollSequenceTrainer(
        in_dim=IN_DIM, 
        hidden_dim=HIDDEN, 
        out_dim=OUT_DIM, 
        population_size=POPULATION,
        learning_rate=0.01,
        sigma=0.05
    )
    print(f"Beginning ICL Regression Training Loop | B={B}, T={T}, Pop={POPULATION}")
    
    for step in range(500):
        # Generate new ICL tasks every formulation step
        x, targets = get_regression_batch(B, T, device=trainer.device)
        
        c_loss, p_avg, p_best = trainer.train_step(x, targets)
        
        if step % 20 == 0:
            print(f"Step {step:03d} | Center MSE: {c_loss:.6f} | Pop Avg MSE: {p_avg:.6f} | Best Pop Member MSE: {p_best:.6f}")
