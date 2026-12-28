# MarKBO

<div align="center">

### Robust Latent Space Bayesian Optimization with Marginalized Kernel

Ziyi Yang · Yifan Zhu · Jinghui Zhong

[![OpenReview](https://img.shields.io/badge/OpenReview-fRlRq8PSjh-b31b1b.svg?style=flat-square)](https://openreview.net/forum?id=fRlRq8PSjh)
[![NeurIPS #S1616, Dec 9, 2026](https://img.shields.io/badge/NeurIPS-2026%20poster-4b44ce.svg?style=flat-square)](https://neurips.cc/virtual/2026/poster/150781)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

[Method](#method) · [Experiments](#experiments) · [Citation](#citation)

</div>

This repository contains the implementation of **Robust Latent Space Bayesian Optimization with Marginalized Kernel**, accepted as a poster at **NeurIPS 2026**.


## Method

### Section 4.1 Marginalized kernel $k_{\mathrm{marg}}(x,x')$

For an input $x$, the VAE encoder produces a Gaussian posterior in the latent space:

```math
q_\phi(z \mid x) = \mathcal{N}(\mu_\phi(x), \Sigma_\phi(x))
```

LSBO typically evaluates a Gaussian process kernel on reparameterized latent samples and therefore ignores encoder uncertainty. We instead start from a latent space base kernel

```math
k_{\mathrm{joint}}((x,z),(x',z')) := k_z(z,z')
```

and integrate over both VAE posteriors. The resulting marginalized kernel is defined directly on observations:

```math
k_{\mathrm{marg}}(x,x') :=
\mathbb{E}_{z \sim q_\phi(z\mid x),\;z' \sim q_\phi(z'\mid x')}[k_z(z,z')]
```

This integrates encoding uncertainty into the Gaussian process surrogate and avoids treating uncertain representations as exact points. The marginalized forms of the linear, quadratic, and RBF base kernels are:

| Latent space base kernel $k_z(z,z')$ | Marginalized kernel $k_{\mathrm{marg}}(x,x')$ |
| --- | --- |
| $z^\top z'$ | $\mu^\top\mu'$ |
| $(z^\top z' + c)^2$ | $\mathrm{tr}(MM') + 2c\,\mu^\top\mu' + c^2$ |
| $\exp(-\lVert z-z'\rVert^2/(2\ell^2))$ | $\lvert I+\ell^{-2}\Sigma_\delta\rvert^{-1/2}\exp(-\mu_\delta^\top(\ell^2I+\Sigma_\delta)^{-1}\mu_\delta/2)$ |

Here,

```math
M = \Sigma + \mu\mu^\top,\qquad
\mu_\delta = \mu-\mu',\qquad
\Sigma_\delta = \Sigma+\Sigma'
```

with $\mu=\mu_\phi(x)$, $\Sigma=\Sigma_\phi(x)$, and corresponding primed quantities for $x'$. The quadratic kernel captures the first two moments of the Gaussian posteriors through $M$, while avoiding the bandwidth sensitivity of the RBF kernel.

### Section 4.2 Latent Geometry-Aware Sampling (LGAS)

Samples from the VAE prior $p(z)=\mathcal{N}(0,I)$ may fall into prior holes, where the aggregate posterior has little support and decoded structures can be invalid. To favor well-supported, high-performing regions, we use the posterior precision to define a local Riemannian metric at each labeled design:

```math
G(\mu(x_i)) = \Sigma^{-1}(x_i)
```

Since metric information is available only at these finitely many points, we interpolate a smooth metric over the latent space and add an isotropic regularizer:

```math
G(z) = \sum_{i=1}^{K} \Sigma^{-1}(x_i)\,\omega_i(z)
+ \lambda\exp(-\tau\lVert z\rVert_2^2)I_d
```

The interpolation weights are Gaussian kernels based on the local Mahalanobis distance to each centroid:

```math
\omega_i(z)=
\exp\left(
-\frac{(z-\mu(x_i))^\top\Sigma^{-1}(x_i)(z-\mu(x_i))}{\rho^2}
\right)
```

The bandwidth $\rho$ is set to the maximum nearest-neighbor Euclidean distance among the selected centroids:

```math
\rho=\max_i\min_{j\ne i}
\lVert\mu(x_i)-\mu(x_j)\rVert_2
```

Here, $\lambda>0$ controls the regularization strength, $\tau>0$ is chosen close to zero so that the regularizer mainly affects regions far from the data-supported latent space, and $I_d$ is the $d$-dimensional identity matrix. The candidate density is defined by the Riemannian volume element:

```math
p_{\mathrm{Riem}}(z) \propto \sqrt{\det G(z)}
```

NUTS first draws a latent candidate set from this density:

```math
\mathcal{Z}_{\mathrm{gen}} = \{z_j\}_{j=1}^{n_{\mathrm{cand}}}
```

Each sample is decoded into a candidate design, giving

```math
\mathcal{X}_{\mathrm{gen}} = \{\hat{x}_j\}_{j=1}^{n_{\mathrm{cand}}}
```

Each decoded candidate is then encoded again to obtain

```math
(\mu_{\hat{x}_j},\Sigma_{\hat{x}_j})
```

The marginalized kernel-based GP is used for Thompson sampling: draw a function sample $\tilde f$ from the GP posterior and choose

```math
x_t = \arg\max_{\hat{x}\in\mathcal{X}_{\mathrm{gen}}}
\tilde f([\mu_{\hat{x}},\Sigma_{\hat{x}}])
```

## Experiments

We evaluate the method on structured black-box optimization tasks, including:

- Molecular design (SELFIES-VAE, $256d$)
- Robot design (GLSO-VAE, $28d$)

## Code

The authors are currently working on papers for other conferences. The complete implementation is expected to be released on the `main` branch before the Lunar New Year (February 5, 2027, CST).

This `preview` branch currently demonstrates the core components from Sections 4.1 and 4.2. The available code is organized as follows:

```text
core/
├── marg_kernel.py  # Marginalized kernels for Gaussian VAE posteriors
└── lgas_nuts.py    # Latent geometry-aware sampling with Pyro NUTS
```

- [`marg_kernel.py`](core/marg_kernel.py) implements expected kernels over Gaussian VAE posteriors: `ExpectedLinearKernel`, `ExpectedPolynomialKernel`, and `ExpectedRBFKernel`. Inputs use the concatenated format `[mean, variance_info]`, where `variance_info` can be `logvar`, `sigma`, or `var`. The polynomial kernel supports powers 1 and 2; power 2 includes the closed-form second-moment correction from the marginalized quadratic kernel.
- [`lgas_nuts.py`](core/lgas_nuts.py) implements latent geometry-aware sampling and draws candidate latent points with Pyro NUTS through `sample_riem_uniform_with_nuts`.

The preview provides the core components for the marginalized surrogate and geometry-aware candidate sampling. The VAE and Bayesian optimization algorithms will be included in the `main` release.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{yang2026robust,
  title     = {Robust Latent Space Bayesian Optimization with Marginalized Kernel},
  author    = {Ziyi Yang and Yifan Zhu and Jinghui Zhong},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=fRlRq8PSjh}
}
```

## Links

- [Paper on OpenReview](https://openreview.net/forum?id=fRlRq8PSjh)
- [Poster on NeurIPS](https://neurips.cc/virtual/2026/poster/150781)
- [Blog post by FanPu Zeng](https://fanpu.io/artifacts/markbo-latent-bayesian-optimization/)

## License

This project is released under the [MIT License](LICENSE).
