import math
import torch
import numpy as np
import pyro
from pyro.infer.mcmc import NUTS, MCMC
from typing import Dict


def compute_rho(centroids: torch.Tensor) -> float:
    """Computes the kernel length scale rho from a set of centroids.
    
    This follows Algorithm 1 in the referenced paper:
        ρ = max_i min_{j≠i} ||c_i - c_j||_2

    Args:
        centroids (torch.Tensor): A tensor of shape (K, D) containing K
            centroid vectors in D-dimensional latent space.

    Returns:
        float: The computed rho value (>= 1e-6).
    """
    if centroids.size(0) < 2:
        return 1.0
    
    dists = torch.cdist(centroids, centroids)
    dists.fill_diagonal_(float('inf'))
    rho = dists.min(dim=1).values.max().item()
    
    # avoid rho=0 in degenerate cases
    return float(max(rho, 1e-6))


def compute_g_diag(
    z: torch.Tensor,
    centroids: torch.Tensor,
    precision: torch.Tensor,
    rho: float,
    lbd: float,
    tau: float = 1e-6,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Computes the diagonal elements of the metric tensor G(z).

    The metric is defined as:
        
        G(z) = Σ_i Σ^{-1}(x_i) · ω_i(z) + λ · exp(-τ||z||²) · I_d

    where the weight function is:
        
        ω_i(z) = exp( - dist_{Σ_i^{-1}}(z, c_i)^2 / ρ^2 )
        dist_{Σ_i^{-1}}(z, c_i)^2 = sum_d ( (z_d - c_{i,d})^2 * Λ_{i,d} )

    Here Λ_i corresponds to the diagonal precision (inverse variance):
        Λ_i = 1 / sigma_i^2

    This function calculates the diagonal of the Riemannian metric tensor for the 
    latent space, based on a mixture of Gaussians defined by the centroids.

    Args:
        z (torch.Tensor): The latent variables being evaluated. 
            Shape: (batch_size, latent_dim).
        centroids (torch.Tensor): The centroid means c_i. 
            Shape: (num_centroids, latent_dim).
        precision (torch.Tensor): The inverse variances (Λ_i,diag = 1 / σ_i^2) 
            of the centroids. Shape: (num_centroids, latent_dim).
        rho (float): The lengthscale hyperparameter ρ for the RBF kernel, 
            controlling the smoothness of the manifold.
        lbd (float): The regularization parameter λ to ensure the metric 
            tensor remains strictly positive definite.
        eps (float): Clamp floor for numerical stability.

    Returns:
        torch.Tensor: The diagonal elements of the metric tensor G(z). 
            Shape: (batch_size, flat_dim).
    """
    # Calculate squared differences: (batch_size, num_centroids, latent_dim)
    diff = z.unsqueeze(1) - centroids.unsqueeze(0)
    
    # Calculate Mahalanobis-like squared distance: (batch_size, num_centroids)
    dist_sq = torch.sum(diff**2 * precision.unsqueeze(0), dim=-1)
    
    # Calculate weights using RBF kernel: (batch_size, num_centroids)
    omega = torch.exp(-dist_sq / (rho**2))
    
    # base: (batch_size, latent_dim) = sum_i m_i * omega_i
    base = torch.sum(precision.unsqueeze(0) * omega.unsqueeze(-1), dim=1)

    # lambda * exp(-τ||z||²)
    # decay: (batch_size, 1)
    if tau > 0.0:
        decay = torch.exp(-tau * torch.sum(z * z, dim=-1, keepdim=True))
    else:
        decay = torch.ones((z.size(0), 1), device=z.device, dtype=z.dtype)

    g_diag = base + lbd * decay

    # numerical safety
    g_diag = torch.clamp(g_diag, min=eps)
    
    return g_diag


class RiemannianVolumePotential:
    """Pyro NUTS potential (negative log unnormalized density).

    We define an unnormalized target density over z via G(z):

        pi(z) ∝ sqrt(det G(z))
        log pi(z) = 0.5 * log det G(z) + C
                 = 0.5 * sum_d log g_d(z) + C

    Pyro's NUTS/HMC uses the potential energy:

        U(z) = -log pi(z)   (constants ignored)
    """
    def __init__(
        self,
        centroids: torch.Tensor,
        precision: torch.Tensor,
        rho: float,
        lbd: float,
        tau: float,
    ):
        self.centroids = centroids.contiguous()
        self.precision = precision.contiguous()  # Λ_i,diag = diag(Λ_i) = 1 / σ_i^2
        self.rho = float(rho)
        self.lbd = float(lbd)
        self.tau = float(tau)


    def __call__(self, params: Dict[str, torch.Tensor]) -> torch.Tensor:
        z = params["z"]
        if z.dim() == 1:
            z_b = z.unsqueeze(0)  # (1, D)
        elif z.dim() == 2:
            z_b = z               # (B, D)
        else:
            raise ValueError(f"Unexpected z shape: {tuple(z.shape)}")

        g_diag = compute_g_diag(
            z=z_b,
            centroids=self.centroids,
            precision=self.precision,
            rho=self.rho,
            lbd=self.lbd,
            tau=self.tau,
        )
        logp = 0.5 * torch.sum(torch.log(g_diag), dim=-1)  # (B,)
        return -logp.sum()


def sample_riem_uniform_with_nuts(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    centroids_idx: np.ndarray,
    total_samples: int = 1000,
    warmup_steps: int = 100,
    num_chains: int = 10,
    lbd: float = 1e-2,
    tau: float = 1e-6,
    target_accept_prob: float = 0.8,
    max_tree_depth: int = 10,
    seed: int = 0,
    disable_progbar: bool = False,
    mp_context: str | None = "fork",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Sample latent points using Pyro NUTS from the Riemannian volume element.

    This function constructs G(z) from a set of centroids (selected from the
    encoder outputs `mu` and `sigma`), defines a potential energy
    U(z) = -log pi(z), and draws samples using Pyro's NUTS.

    Args:
        mu: Encoder mean tensor. Shape: (B, D).
        sigma: Encoder standard deviation tensor. Shape: (B, D). Values
            should be strictly positive.
        centroids_idx: 1D array of indices (into batch dimension B) selecting
            which entries of (mu, sigma) are used as centroids. Shape: (K,).
        total_samples: Total number of samples to return across all chains.
        warmup_steps: Number of warmup/adaptation steps for NUTS.
        num_chains: Number of MCMC chains.
        lbd: Diagonal regularization coefficient for the metric tensor.
        tau: Nonnegative decay rate for the regularizer term exp(- τ * ||z||^2).
        target_accept_prob: Target acceptance probability for NUTS step size
            adaptation.
        max_tree_depth: Maximum tree depth for NUTS.
        seed: Random seed used for Pyro, PyTorch, and NumPy.
        disable_progbar: Whether to disable Pyro's progress bar.
        mp_context: Multiprocessing context used by Pyro MCMC when num_chains > 1
            (e.g., "fork", "spawn"). If num_chains == 1, multiprocessing is not
            used.
        device: Device to move the returned samples to. If None, samples are
            returned on the same device as the input `mu`.

    Returns:
        torch.Tensor: The generated latent samples. Shape: (total_samples, D).
    """
    if mu.dim() != 2 or sigma.dim() != 2:
        raise ValueError(
            f"`mu` and `sigma` must be 2D tensors with shape (batch_size, latent_dim). "
            f"Got mu: {tuple(mu.shape)}, sigma: {tuple(sigma.shape)}. "
        )

    if mu.shape != sigma.shape:
        raise ValueError(f"mu and sigma must have same shape, got {mu.shape} vs {sigma.shape}")

    return_device = torch.device(mu.device if device is None else device)
    
    pyro.set_rng_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    run_device = torch.device("cpu")
    mu = mu.detach().to(run_device)
    sigma = sigma.detach().to(run_device)

    # 1. Extract and flatten centroids
    centroids_mu = mu[centroids_idx]
    centroids_sigma = sigma[centroids_idx]

    centroids_flat = centroids_mu.contiguous()
    centroids_sigma_flat = torch.clamp(centroids_sigma, min=1e-6)
    # Calculate Λ_i = 1 / sigma^2
    precision_i_flat = (1.0 / (centroids_sigma_flat ** 2)).contiguous()

    rho = compute_rho(centroids_flat)

    potential = RiemannianVolumePotential(
        centroids=centroids_flat,
        precision=precision_i_flat,
        rho=rho,
        lbd=lbd,
        tau=tau,
    )

    samples_per_chain = int(math.ceil(total_samples / num_chains))

    # Randomly select existing centroids as the starting points
    with torch.no_grad():
        pick = torch.randint(0, centroids_flat.size(0), (num_chains,))
        z0 = centroids_flat[pick]

    # Pyro NUTS kernel
    nuts_kernel = NUTS(
        potential_fn=potential,
        adapt_step_size=True,
        adapt_mass_matrix=True,
        target_accept_prob=target_accept_prob,
        max_tree_depth=max_tree_depth,
    )

    mp_ctx = mp_context if num_chains > 1 else None

    mcmc = MCMC(
        kernel=nuts_kernel,
        num_samples=samples_per_chain,
        warmup_steps=warmup_steps,
        num_chains=num_chains,
        initial_params={"z": z0},
        mp_context=mp_ctx,
        disable_progbar=disable_progbar,
    )

    mcmc.run()
    # mcmc.summary()

    z_samples: torch.Tensor = mcmc.get_samples(group_by_chain=False)["z"]
    z_samples = z_samples[:total_samples]
    z_final = z_samples.to(return_device)

    return z_final
