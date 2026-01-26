import torch
from dataclasses import dataclass
from tqdm import tqdm

from model import ScoreNetwork
from reward import RewardModel


@dataclass
class SMCConfig:
    """
    Configuration for the SMC sampler (based on VP-SDE in continuous time).
    """
    # SMC hyperparameters
    num_particles: int = 8192 # 2^13
    num_steps: int = 500
    ess_threshold_ratio: float = 0.5
    
    # Noise scheduler hyperparameters
    beta_min: float = 0.1
    beta_max: float = 20.0
    eps: float = 1e-3

    # Dataset information
    dim: int = 30

    # Device
    device: str = "cpu"


class NoiseScheduler:
    """
    VP-SDE based noise scheduler for diffusion-based SMC (continuous time).
    
    VP-SDE:
        Forward:  dx = f(x,t)dt + g(t)dw,  where f(x,t) = -0.5*β(t)*x, g(t) = √β(t)
        Reverse:  dx = [f(x,t) - g(t)²·score(x,t)]dt + g(t)dw̄
    
    β(t) follows DDPM linear schedule: β(t) = β_1 + t*(β_T - β_1) for t ∈ [0, 1]
    """
    def __init__(
        self,
        smc_config: SMCConfig
    ):
        """
        Initialize the noise scheduler.

        Args:
            smc_config: Configuration for the SMC sampler.
        """
        self.num_steps = smc_config.num_steps
        self.beta_min = smc_config.beta_min
        self.beta_max = smc_config.beta_max
        self.eps = smc_config.eps
        self.device = smc_config.device

        # Continuous timesteps t ∈ [0, 1]
        self.timesteps = torch.linspace(1.0, self.eps, self.num_steps, device=self.device)  # Reverse process
        self.dt = self.timesteps[1] - self.timesteps[0]
    
    def get_beta(self, t: float) -> float:
        """
        Get β(t) at continuous time t ∈ [0, 1].
        Linear schedule: β(t) = β_min + t * (β_max - β_min)

        Args:
            t: Continuous time in [0, 1].

        Returns:
            β(t) value.
        """
        return self.beta_min + t * (self.beta_max - self.beta_min)
    
    def drift_coefficient(self, t: float) -> float:
        """
        Get the drift coefficient f(t) for VP-SDE.
        f(x, t) = -0.5 * β(t) * x

        Args:
            t: Continuous time in [0, 1].

        Returns:
            Drift coefficient at time t.
        """
        return -0.5 * self.get_beta(t)
    
    def diffusion_coefficient(self, t: float) -> float:
        """
        Get the diffusion coefficient g(t) for VP-SDE.
        g(t) = √β(t)

        Args:
            t: Continuous time in [0, 1].

        Returns:
            Diffusion coefficient at time t.
        """
        return self.get_beta(t) ** 0.5
    
    def get_alpha_bar(self, t: float) -> float:
        """
        Compute ᾱ(t) = exp(-∫_0^t β(s) ds) for VP-SDE.
        
        For the forward process x_t = √ᾱ_t * x_0 + √(1 - ᾱ_t) * ε
        """
        integral = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * (t ** 2)
        return torch.exp(torch.tensor(-integral, device=self.device))


class RewardScheduler:
    """
    Controls β_t (inverse temperature for reward) over time.
    Note: This is different from the diffusion beta.
    """
    def __init__(self, beta_start: float = 0.0, beta_end: float = 1.0):
        self.beta_start = beta_start
        self.beta_end = beta_end
    
    def get_beta(self, t: float) -> float:
        """
        Get β_t at continuous time t ∈ [0, 1].
        Linear schedule: β_t = β_start + (1 - t) * (β_end - β_start)
        
        At t=1 (start of reverse, noisy): β = β_start = 0
        At t=0 (end of reverse, clean): β = β_end = 1

        Args:
            t: Continuous time in [0, 1].

        Returns:
            β_t value.
        """
        return self.beta_start + (1 - t) * (self.beta_end - self.beta_start)
    
    def get_beta_gradient(self, t: float) -> float:
        """
        Get the gradient of β_t at continuous time t ∈ [0, 1].
        Gradient: dβ_t/dt = -(β_end - β_start)
        
        Since β increases as t decreases (reverse process), dβ/dt < 0.

        Args:
            t: Continuous time in [0, 1].

        Returns:
            Gradient of β_t.
        """
        return -(self.beta_end - self.beta_start)


class SDESampler:
    """
    Pure VP-SDE reverse sampler (no reward).
    Used to verify that the basic SDE implementation correctly recovers
    the pretrained distribution.
    
    VP-SDE Reverse:
        dx = [f(x,t) - g(t)²·score(x,t)]dt + g(t)dw̄
    
    where f(x,t) = -0.5*β(t)*x, g(t) = √β(t)
    """
    def __init__(
        self,
        noise_scheduler: NoiseScheduler,
        score_network: ScoreNetwork,
        smc_config: SMCConfig
    ):
        """
        Initialize the SDE sampler.

        Args:
            noise_scheduler: Noise scheduler for VP-SDE.
            score_network: Score network for computing ∇log p_t(x).
            smc_config: Configuration (uses num_particles, num_steps, dim).
        """
        self.noise_scheduler = noise_scheduler
        self.score_network = score_network
        
        self.num_particles = smc_config.num_particles
        self.num_steps = smc_config.num_steps
        self.dim = smc_config.dim
        self.device = smc_config.device
    
    def _reverse_sde_step(self, particles: torch.Tensor, score: torch.Tensor, t: float, dt: float) -> torch.Tensor:
        """
        One step of VP-SDE reverse process using Euler-Maruyama.
        
        x_{new} = x + [0.5*β(t)*x + β(t)*score] * dt + √β(t) * √dt * z
        
        Args:
            particles: Current particles (N, D).
            score: Score ∇log p_t(x) at current position (N, D).
            t: Current time.
            dt: Time step size (positive).
        
        Returns:
            Updated particles.
        """
        beta_t = self.noise_scheduler.get_beta(t)
        g_t = self.noise_scheduler.diffusion_coefficient(t)  # √β(t)
        
        # Reverse drift: 0.5*β*x + β*score = 0.5*β*x + g²*score
        drift = 0.5 * beta_t * particles + beta_t * score
        
        # Noise term
        noise = torch.randn_like(particles)
        
        # Euler-Maruyama step
        particles_new = particles + drift * dt + g_t * (dt ** 0.5) * noise
        
        return particles_new
    
    def sample(self) -> torch.Tensor:
        """
        Sample from the pretrained distribution using VP-SDE reverse process.
        
        Returns:
            Final particles (N, D).
        """
        # Initialize from prior N(0, I)
        particles = torch.randn(self.num_particles, self.dim, device=self.device)
        
        timesteps = self.noise_scheduler.timesteps  # [1.0, ..., eps]
        
        for k in tqdm(range(self.num_steps - 1), desc="SDE Sampling"):
            t_k = timesteps[k].item()
            t_k_next = timesteps[k + 1].item()
            dt = t_k - t_k_next  # positive (time decreases)
            
            # Compute score at current position
            score = self.score_network.forward(particles, t_k)
            
            # Move particles
            particles = self._reverse_sde_step(particles, score, t_k, dt)
        
        return particles


class SMCSampler:
    """
    SMC sampler (Ren et al., 2025)
    """
    def __init__(
        self,
        noise_scheduler: NoiseScheduler,
        score_network: ScoreNetwork,
        reward_model: RewardModel,
        reward_scheduler: RewardScheduler,
        smc_config: SMCConfig
    ):
        """
        Initialize the SMC sampler.

        Args:
            noise_scheduler: Noise scheduler for the SMC sampler.
            score_network: Score network for computing the score function.
            reward_model: Reward model for computing the reward function.
            reward_scheduler: Reward scheduler for controlling the reward temperature over time.
            smc_config: Configuration for the SMC sampler
        """
        self.noise_scheduler = noise_scheduler
        self.score_network = score_network
        self.reward_model = reward_model
        self.reward_scheduler = reward_scheduler

        # SMC hyperparameters
        self.num_particles = smc_config.num_particles
        self.num_steps = smc_config.num_steps
        self.ess_threshold = smc_config.ess_threshold_ratio * smc_config.num_particles

        # Dataset information
        self.dim = smc_config.dim
        self.device = smc_config.device
        
        self.particles = None
        self.log_weights = None
    
    def _initialize_particles(self) -> torch.Tensor:
        """
        Initialize the particles from prior distribution (standard Gaussian).
        """
        return torch.randn(self.num_particles, self.dim, device=self.device)
    
    def _initialize_weights(self) -> torch.Tensor:
        """
        Initialize the weights for SMC (uniform).
        """
        return torch.zeros(self.num_particles, device=self.device)
    
    def _move_particles(self, particles: torch.Tensor, score: torch.Tensor, t_k: float, dt: float, grad_r: torch.Tensor = None) -> torch.Tensor:
        """
        Modified for Reward-tilted SDE (Prop 3.4 / Eq 29).
        Drift adjustment: Adds (β_t / 2) * σ_t^2 * ∇r(x) to the score term.
        """
        f_coef = self.noise_scheduler.drift_coefficient(t_k)    # f(x,t) coeff
        g_coef = self.noise_scheduler.diffusion_coefficient(t_k) # σ_t
        diffusion_sq = g_coef ** 2 

        # Standard Reverse Drift: f(x) - g^2 * score
        # FKC Reward Drift: f(x) - g^2 * (score + 0.5 * beta_t * ∇r)
        # (Note: In Eq 29, drift is (-f + σ²∇log q + βσ²/2∇r). 
        # Our f_coef is negative (-0.5β), representing the forward drift f(x).
        # The reverse formulation subtracts the score part.)
        
        effective_score = score
        if grad_r is not None:
            beta_t = self.reward_scheduler.get_beta(t_k)
            effective_score = score + 0.5 * beta_t * grad_r

        # Reverse SDE step
        reverse_drift = f_coef * particles - diffusion_sq * effective_score
        
        noise = torch.randn_like(particles)
        
        # Euler-Maruyama (dt is positive here representing the step size)
        particles_new = particles - reverse_drift * dt + g_coef * (abs(dt) ** 0.5) * noise
        
        return particles_new

    def _reweights(self, particles: torch.Tensor, score: torch.Tensor, grad_r: torch.Tensor, r_val: torch.Tensor, t_k: float, dt: float) -> torch.Tensor:
        """
        Compute FKC weight update (Prop 3.4 / Eq 30).
        dw_t = [ dβ/dt * r + <β∇r, (σ²/2)∇log q - f(x)> ] dt
        
        Note: All inputs (particles, score, grad_r, r_val) should be computed
        at the SAME position (before particle move).
        """
        # 1. Get coefficients
        beta_t = self.reward_scheduler.get_beta(t_k)
        d_beta_dt = self.reward_scheduler.get_beta_gradient(t_k)
        sigma_sq = self.noise_scheduler.diffusion_coefficient(t_k) ** 2
        
        # forward drift f(x) = -0.5 * beta_diff(t) * x
        f_drift = self.noise_scheduler.drift_coefficient(t_k) * particles 

        # 2. Compute term 1: dβ/dt * r(x) (Eq. 30 first term)
        # Paper: ∂βt/∂t * r(xt)
        # d_beta_dt = -1 (β increases as t decreases)
        # So term1 = (-1) * r = -r
        term1 = d_beta_dt * r_val

        # 3. Compute term 2: <β∇r, (σ²/2)∇log q - f(x)>
        # Vector inside inner product: (σ²/2)*score - f_drift
        vec_inner = (0.5 * sigma_sq * score) - f_drift
        
        # Inner product <∇r, ...>
        # grad_r shape: (N, dim), vec_inner shape: (N, dim) -> dot product per particle
        inner_product = torch.sum(grad_r * vec_inner, dim=1)
        term2 = beta_t * inner_product

        # 4. Total log-weight change g_t(x)
        log_weight_change = term1 + term2
        
        # Update log weights (accumulate)
        self.log_weights = self.log_weights + log_weight_change * abs(dt)
        
        return self.log_weights

    def _compute_ess(self) -> float:
        # Convert log weights to linear weights for ESS calculation
        max_log_w = torch.max(self.log_weights)
        w = torch.exp(self.log_weights - max_log_w)
        w = w / torch.sum(w)
        return 1.0 / torch.sum(w ** 2).item()

    def _resample_particles(self):
        """Systematic resampling using log-weights."""
        # Convert log weights to normalized linear weights
        max_log_w = torch.max(self.log_weights)
        weights = torch.exp(self.log_weights - max_log_w)
        weights = weights / torch.sum(weights)

        # Multinomial resampling (simpler than systematic for torch)
        indices = torch.multinomial(weights, self.num_particles, replacement=True)

        self.particles = self.particles[indices]
        
        # Reset weights after resampling
        self.log_weights = torch.zeros(self.num_particles, device=self.device)

    def sample(self):
        """
        Implement the SMC algorithm with VP-SDE reverse process.
        
        Algorithm order (per step):
        1. Compute score, reward, gradient at current position
        2. Reweight particles (FKC correction) - uses current position
        3. Resample if ESS is low
        4. Move particles to next position
        """
        # Initialize particles and weights
        self.particles = self._initialize_particles()
        self.log_weights = self._initialize_weights()

        timesteps = self.noise_scheduler.timesteps

        for k in tqdm(range(self.num_steps - 1), desc="SMC Sampling"):
            t_k = timesteps[k].item()
            t_k_next = timesteps[k + 1].item()
            dt = t_k - t_k_next

            # 1. Compute the score function and reward at CURRENT position
            score = self.score_network.forward(self.particles, t_k)
            r_val = self.reward_model.compute(self.particles)
            grad_r = self.reward_model.compute_grad(self.particles)

            # (DriftLite) Compute the optimal control by solving a linear system
            # TODO: Implement the optimal control computation

            # 2. Reweights (FKC Correction) - using current position
            # All values (particles, score, grad_r, r_val) are at the same position
            self._reweights(self.particles, score, grad_r, r_val, t_k, dt)
            
            # 3. Resample particles if ESS drops below threshold
            if self._compute_ess() < self.ess_threshold:
                self._resample_particles()

            # 4. Move particles to next position
            self.particles = self._move_particles(self.particles, score, t_k, dt, grad_r)
            
            # Periodically normalize log weights for numerical stability
            if k % 50 == 0 and k > 0:
                self.log_weights = self.log_weights - torch.mean(self.log_weights)

        return self.particles, self.log_weights
