import torch
from linear_operator.operators import (
    LinearOperator,
    LowRankRootLinearOperator,
    MatmulLinearOperator,
    RootLinearOperator,
)
from torch import Tensor

from gpytorch.constraints import Interval, Positive
from gpytorch.kernels.kernel import Kernel
from gpytorch.priors import Prior


class ExpectedRBFKernel(Kernel):
    r"""
    Computes the Expected RBF Kernel (Marginalized Kernel) between two Gaussian
    distributions parameterized by their means and log-variances.
    
    This is particularly useful for calculating the MMD between VAE posteriors.
    The input tensors `x1` and `x2` are expected to contain the mean and the 
    log-variance concatenated along the last dimension. If the latent space 
    dimensionality is `d`, the last dimension of `x` must be `2d`.

    .. math::
        \begin{equation*}
            \mathbb{E}[k(z, z')] = \prod_{i=1}^d \left( \frac{\ell_i^2}{\ell_i^2 + S_i} \right)^{\frac{1}{2}}
            \exp \left( -\frac{1}{2} \sum_{i=1}^d \frac{(\mu_{1,i} - \mu_{2,i})^2}{\ell_i^2 + S_i} \right)
        \end{equation*}

    where:
    * :math:`S_i = \sigma_{1,i}^2 + \sigma_{2,i}^2`
    * :math:`\ell_i` is the lengthscale parameter.

    Args:
        input_type (str, optional): Specifies how to interpret the second half of the input.
            Must be one of "logvar" (default), "sigma", or "var".
        ard_num_dims (int, optional): Set this to use a separate lengthscale per latent dimension.
            The value should be `d` (not `2d`). Default: `None`.
        batch_shape (torch.Size, optional): Set this to use a separate lengthscale per batch of input data.
            Default: `torch.Size([])`.
        lengthscale_prior (Prior, optional): Set this to apply a prior to the lengthscale parameter.
            Default: `None`.
        lengthscale_constraint (Constraint, optional): Set this to apply a constraint to the lengthscale parameter.
            Default: `Positive`.

    Example:
        >>> # d = 5 (latent dimensions), so input feature dim is 10
        >>> x = torch.randn(10, 10)  # 10 samples, 10 features (5 mean + 5 var)
        >>> # Simple option
        >>> covar_module = gpytorch.kernels.ScaleKernel(ExpectedRBFKernel())
        >>> # ARD option (different lengthscale for each latent dimension)
        >>> covar_module = gpytorch.kernels.ScaleKernel(ExpectedRBFKernel(ard_num_dims=5))
        >>> covar = covar_module(x)  # Output: LinearOperator of size (10 x 10)
    """

    has_lengthscale = True
    VALID_INPUT_TYPES = ("logvar", "sigma", "var")

    def __init__(self, input_type: str = "logvar", **kwargs):
        super().__init__(**kwargs)
        if input_type not in self.VALID_INPUT_TYPES:
            raise ValueError(
                f"input_type must be one of {self.VALID_INPUT_TYPES}, "
                f"but got '{input_type}'"
            )
        self.input_type = input_type

    def _to_variance(self, raw: Tensor) -> Tensor:
        """Convert the raw second-half of the input to variance."""
        if self.input_type == "logvar":
            return raw.exp()
        elif self.input_type == "sigma":
            return raw.pow(2)
        else:  # "var"
            return raw

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        # Check if the feature dimension is even (mean + variance info)
        if x1.size(-1) % 2 != 0:
            raise ValueError(
                f"Expected the last dimension of x1 to be even (mean and {self.input_type}), "
                f"but got {x1.size(-1)}"
            )

        d = x1.size(-1) // 2

        # Extract means and variances
        mu1 = x1[..., :d]
        var1 = self._to_variance(x1[..., d:])

        mu2 = x2[..., :d]
        var2 = self._to_variance(x2[..., d:])

        if diag:
            # If diag=True, we only compute the diagonal of the covariance matrix
            delta_sq = (mu1 - mu2).pow(2)
            S = var1 + var2
        else:
            # For full covariance matrix, we need pairwise computations
            # Expand dimensions to leverage PyTorch broadcasting: (..., N, M, d)
            mu1 = mu1.unsqueeze(-2)    # (..., N, 1, d)
            var1 = var1.unsqueeze(-2)  # (..., N, 1, d)
            mu2 = mu2.unsqueeze(-3)    # (..., 1, M, d)
            var2 = var2.unsqueeze(-3)  # (..., 1, M, d)

            delta_sq = (mu1 - mu2).pow(2)
            S = var1 + var2

        # Get squared lengthscale
        # self.lengthscale has shape (*batch_shape, 1, ard_num_dims) or (*batch_shape, 1, 1)
        l2 = self.lengthscale.pow(2)

        if not diag:
            # Expand lengthscale to match the pairwise matrix shape
            l2 = l2.unsqueeze(-2)

        # Denominator: (\ell^2 + S)
        denominator = l2 + S

        # 1. Compute the determinant factor: \prod (\ell^2 / (\ell^2 + S))^{1/2}
        # We compute this in log-space for numerical stability
        log_det_factor = 0.5 * (torch.log(l2) - torch.log(denominator)).sum(dim=-1)

        # 2. Compute the exponential factor: \exp( -0.5 * \sum \delta^2 / (\ell^2 + S) )
        exp_term = -0.5 * (delta_sq / denominator).sum(dim=-1)

        # Combine both factors
        return torch.exp(log_det_factor + exp_term)
    

class ExpectedLinearKernel(Kernel):
    r"""
    Computes the Expected Linear Kernel between two independent Gaussian distributions
    parameterized by their means and variance.

    The input tensors ``x1`` and ``x2`` are expected to contain ``[mu, var]``
    concatenated along the last dimension. If the latent dimensionality is ``d``,
    the last dimension must be ``2d``.

    Given :math:`z \sim \mathcal{N}(\boldsymbol{\mu}_1, \mathrm{diag}(\boldsymbol{\sigma}_1^2))`
    and :math:`z' \sim \mathcal{N}(\boldsymbol{\mu}_2, \mathrm{diag}(\boldsymbol{\sigma}_2^2))`
    independently:

    .. math::

        \mathbb{E}\!\left[ k(z, z') \right] = \sum_i v_i \, \mu_{1,i} \, \mu_{2,i}

    where :math:`v_i` is the (possibly per-dimension) variance parameter.

    Since the expected linear kernel depends only on the means, it performs
    first-moment matching only. The variance information in the input is not
    used but the ``[mu, var]`` format is kept for interface consistency
    with other expected kernels.

    Internally uses :class:`~linear_operator.operators.RootLinearOperator` /
    :class:`~linear_operator.operators.MatmulLinearOperator` for :math:`O(Nd)`
    matrix-vector products, following :class:`~gpytorch.kernels.LinearKernel`.

    .. note::

        This kernel already contains a ``variance`` parameter acting as an output
        scale. Wrapping it in :class:`~gpytorch.kernels.ScaleKernel` would introduce
        redundant parameterization.

    The second half of the input is interpreted according to ``input_type``:

    * ``"logvar"`` (default): log-variance, i.e. :math:`\log \sigma^2`
    * ``"sigma"``: standard deviation :math:`\sigma`
    * ``"var"``: variance :math:`\sigma^2`

    Args:
        input_type (str, optional): How to interpret the second half of the input.
            Not used in computation; kept for interface consistency.
            Default: ``"logvar"``.
        ard_num_dims (int, optional): Set this to use a separate variance for each
            latent dimension. Should be ``d`` (not ``2d``). Default: ``None``.
        batch_shape (torch.Size, optional): Set this for independent parameter sets
            per batch. Default: ``torch.Size([])``.
        variance_prior (Prior, optional): Prior on the variance parameter.
            Default: ``None``.
        variance_constraint (Constraint, optional): Constraint on the variance
            parameter. Default: ``Positive``.

    Example:
        >>> # d = 5, input dim = 10
        >>> x = torch.randn(10, 10)  # 10 samples: [mu(5), logvar(5)]
        >>> covar_module = ExpectedLinearKernel()
        >>> covar = covar_module(x)  # Output: LinearOperator of size (10 x 10)
        >>>
        >>> # ARD: different variance per latent dimension
        >>> covar_module = ExpectedLinearKernel(ard_num_dims=5)
        >>>
        >>> # Input is [mu, sigma] instead of [mu, logvar]
        >>> covar_module = ExpectedLinearKernel(input_type="sigma")
    """

    VALID_INPUT_TYPES = ("logvar", "sigma", "var")

    def __init__(
        self,
        input_type: str = "logvar",
        ard_num_dims: int | None = None,
        variance_prior: Prior | None = None,
        variance_constraint: Interval | None = None,
        **kwargs,
    ):
        # Note: ard_num_dims is NOT forwarded to the base class, because the base
        # class debug check compares it against x.size(-1) which is 2d (not d).
        super().__init__(**kwargs)
        if input_type not in self.VALID_INPUT_TYPES:
            raise ValueError(
                f"input_type must be one of {self.VALID_INPUT_TYPES}, "
                f"but got '{input_type}'"
            )
        self.input_type = input_type

        if variance_constraint is None:
            variance_constraint = Positive()

        variance_num_dims = 1 if ard_num_dims is None else ard_num_dims
        self.register_parameter(
            name="raw_variance",
            parameter=torch.nn.Parameter(
                torch.zeros(*self.batch_shape, 1, variance_num_dims)
            ),
        )
        if variance_prior is not None:
            if not isinstance(variance_prior, Prior):
                raise TypeError(
                    "Expected gpytorch.priors.Prior but got "
                    + type(variance_prior).__name__
                )
            self.register_prior(
                "variance_prior",
                variance_prior,
                lambda m: m.variance,
                lambda m, v: m._set_variance(v),
            )
        self.register_constraint("raw_variance", variance_constraint)

    # ------------------------------------------------------------------
    #  variance property (mirrors LinearKernel)
    # ------------------------------------------------------------------

    @property
    def variance(self) -> Tensor:
        return self.raw_variance_constraint.transform(self.raw_variance)

    @variance.setter
    def variance(self, value: float | Tensor) -> None:
        self._set_variance(value)

    def _set_variance(self, value: float | Tensor) -> None:
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_variance)
        self.initialize(
            raw_variance=self.raw_variance_constraint.inverse_transform(value)
        )

    # ------------------------------------------------------------------
    #  forward
    # ------------------------------------------------------------------

    def forward(
        self, x1: Tensor, x2: Tensor, diag: bool = False, **params
    ) -> Tensor | LinearOperator:
        if x1.size(-1) % 2 != 0:
            raise ValueError(
                f"Expected the last dimension of x1 to be even "
                f"(mean and {self.input_type}), but got {x1.size(-1)}"
            )

        d = x1.size(-1) // 2

        # Only the mean halves matter for the linear kernel
        mu1 = x1[..., :d]
        mu2 = x2[..., :d]

        # Scale by sqrt(variance), same trick as LinearKernel
        mu1_ = mu1 * self.variance.sqrt()

        if x1.size() == x2.size() and torch.equal(x1, x2):
            # Exploit low-rank structure: K = mu1_ @ mu1_^T
            n, d_ = mu1_.shape[-2:]
            prod = (
                RootLinearOperator(mu1_)
                if d_ > n
                else LowRankRootLinearOperator(mu1_)
            )
        else:
            mu2_ = mu2 * self.variance.sqrt()
            prod = MatmulLinearOperator(mu1_, mu2_.transpose(-2, -1))

        if diag:
            return prod.diagonal(dim1=-1, dim2=-2)
        else:
            return prod


class ExpectedPolynomialKernel(Kernel):
    r"""
    Computes the Expected Polynomial Kernel between two independent Gaussian
    distributions parameterized by their means and variance information.

    The input tensors ``x1`` and ``x2`` are expected to contain ``[mu, variance_info]``
    concatenated along the last dimension. If the latent dimensionality is ``d``,
    the last dimension must be ``2d``.

    Supports ``power=1`` and ``power=2``. Higher-order moments of
    :math:`z^\top z'` (a sum of products of correlated Gaussians) do not have
    simple closed forms for general diagonal-covariance inputs.

    **Power 1** (linear with offset — variance info unused):

    .. math::

        \mathbb{E}[z^\top z' + c] = \boldsymbol{\mu}_1^\top \boldsymbol{\mu}_2 + c

    **Power 2** (quadratic, up to second-moment matching):

    Defining the second-moment matrix
    :math:`M_k = \Sigma_k + \boldsymbol{\mu}_k \boldsymbol{\mu}_k^\top`:

    .. math::

        \mathbb{E}\!\left[(z^\top z' + c)^2\right]
        = \mathrm{tr}(M_1 M_2) \;+\; 2c\,\boldsymbol{\mu}_1^\top\boldsymbol{\mu}_2 \;+\; c^2

    For diagonal covariances
    :math:`\Sigma_k = \mathrm{diag}(\boldsymbol{\sigma}_k^2)`, this decomposes
    into a **deterministic** term (the kernel applied to the means) and a
    **stochastic correction** equal to :math:`\mathrm{Var}(z^\top z')`:

    .. math::

        \underbrace{(\boldsymbol{\mu}_1^\top\boldsymbol{\mu}_2 + c)^2}_{\text{deterministic}}
        \;\;+\;\;
        \underbrace{\sum_{i=1}^{d}\!\left(
            \sigma_{1,i}^2\,\sigma_{2,i}^2
            + \sigma_{1,i}^2\,\mu_{2,i}^2
            + \mu_{1,i}^2\,\sigma_{2,i}^2
        \right)}_{\mathrm{Var}(z^\top z')}

    The stochastic correction vanishes when both distributions are Dirac deltas
    (zero variance), recovering the ordinary polynomial kernel.

    The second half of the input is interpreted according to ``input_type``:

    * ``"logvar"`` (default): log-variance, i.e. :math:`\log \sigma^2`
    * ``"sigma"``: standard deviation :math:`\sigma`
    * ``"var"``: variance :math:`\sigma^2`

    Args:
        power (int): Polynomial degree. Must be ``1`` or ``2``. Default: ``2``.
        input_type (str, optional): How to interpret the second half of the input.
            Default: ``"logvar"``.
        batch_shape (torch.Size, optional): Set this for independent parameter sets
            per batch. Default: ``torch.Size([])``.
        offset_prior (Prior, optional): Prior on the offset :math:`c`.
            Default: ``None``.
        offset_constraint (Constraint, optional): Constraint on offset.
            Default: ``Positive``.

    Example:
        >>> # d = 5, input dim = 10
        >>> x = torch.randn(10, 10)  # [mu(5), logvar(5)]
        >>> # Quadratic expected kernel (default)
        >>> covar_module = ExpectedPolynomialKernel(power=2)
        >>> covar = covar_module(x)  # Output: Tensor of size (10 x 10)
        >>>
        >>> # Wrap with ScaleKernel
        >>> covar_module = gpytorch.kernels.ScaleKernel(ExpectedPolynomialKernel())
        >>>
        >>> # Input is [mu, sigma]
        >>> covar_module = ExpectedPolynomialKernel(input_type="sigma")
    """

    VALID_INPUT_TYPES = ("logvar", "sigma", "var")

    def __init__(
        self,
        power: int = 2,
        input_type: str = "logvar",
        offset_prior: Prior | None = None,
        offset_constraint: Interval | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Handle tensor power (following PolynomialKernel convention)
        if torch.is_tensor(power):
            if power.numel() > 1:
                raise RuntimeError(
                    "Cannot create an ExpectedPolynomialKernel with more than one power"
                )
            power = power.item()
        if power not in (1, 2):
            raise ValueError(
                f"ExpectedPolynomialKernel only supports power=1 or power=2, "
                f"but got {power}. Higher-order expected polynomial kernels do not "
                f"have a simple closed form for Gaussian inputs."
            )
        if input_type not in self.VALID_INPUT_TYPES:
            raise ValueError(
                f"input_type must be one of {self.VALID_INPUT_TYPES}, "
                f"but got '{input_type}'"
            )

        self.power = power
        self.input_type = input_type

        if offset_constraint is None:
            offset_constraint = Positive()

        self.register_parameter(
            name="raw_offset",
            parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1)),
        )
        if offset_prior is not None:
            if not isinstance(offset_prior, Prior):
                raise TypeError(
                    "Expected gpytorch.priors.Prior but got "
                    + type(offset_prior).__name__
                )
            self.register_prior(
                "offset_prior",
                offset_prior,
                lambda m: m.offset,
                lambda m, v: m._set_offset(v),
            )
        self.register_constraint("raw_offset", offset_constraint)

    # ------------------------------------------------------------------
    #  offset property (mirrors PolynomialKernel)
    # ------------------------------------------------------------------

    @property
    def offset(self) -> Tensor:
        return self.raw_offset_constraint.transform(self.raw_offset)

    @offset.setter
    def offset(self, value: Tensor) -> None:
        self._set_offset(value)

    def _set_offset(self, value: Tensor) -> None:
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_offset)
        self.initialize(
            raw_offset=self.raw_offset_constraint.inverse_transform(value)
        )

    # ------------------------------------------------------------------
    #  helpers
    # ------------------------------------------------------------------

    def _to_variance(self, raw: Tensor) -> Tensor:
        """Convert the raw second-half of the input to variance."""
        if self.input_type == "logvar":
            return raw.exp()
        elif self.input_type == "sigma":
            return raw.pow(2)
        else:  # "var"
            return raw

    # ------------------------------------------------------------------
    #  forward
    # ------------------------------------------------------------------

    def forward(
        self, x1: Tensor, x2: Tensor, diag: bool = False, **params
    ) -> Tensor:
        if x1.size(-1) % 2 != 0:
            raise ValueError(
                f"Expected the last dimension of x1 to be even "
                f"(mean and {self.input_type}), but got {x1.size(-1)}"
            )

        d = x1.size(-1) // 2
        mu1 = x1[..., :d]
        mu2 = x2[..., :d]

        # ----- power == 1 -----
        # E[z^T z' + c] = mu1^T mu2 + c   (variance info unused)
        if self.power == 1:
            offset = self.offset.view(*self.batch_shape, 1, 1)
            if diag:
                return (mu1 * mu2).sum(dim=-1) + self.offset
            else:
                return torch.matmul(mu1, mu2.transpose(-2, -1)) + offset

        # ----- power == 2 -----
        var1 = self._to_variance(x1[..., d:])
        var2 = self._to_variance(x2[..., d:])

        if diag:
            # mu_inner: (..., N) — per-sample inner product of means
            mu_inner = (mu1 * mu2).sum(dim=-1)
            det_term = (mu_inner + self.offset).pow(2)

            # Stochastic correction  =  Var(z^T z')
            #   = sum_i ( σ1_i² σ2_i²  +  σ1_i² μ2_i²  +  μ1_i² σ2_i² )
            var_correction = (
                var1 * var2 + var1 * mu2.pow(2) + mu1.pow(2) * var2
            ).sum(dim=-1)

            return det_term + var_correction

        else:
            offset = self.offset.view(*self.batch_shape, 1, 1)

            # mu_inner: (..., N, M) — pairwise inner products of means
            mu_inner = torch.matmul(mu1, mu2.transpose(-2, -1))
            det_term = (mu_inner + offset).pow(2)

            # Stochastic correction via three matrix multiplications:
            #   Σ_i σ1_i² σ2_i²   →   var1 @ var2^T
            #   Σ_i σ1_i² μ2_i²   →   var1 @ (μ2²)^T
            #   Σ_i μ1_i² σ2_i²   →   (μ1²) @ var2^T
            var_var = torch.matmul(var1, var2.transpose(-2, -1))
            var_mu = torch.matmul(var1, mu2.pow(2).transpose(-2, -1))
            mu_var = torch.matmul(mu1.pow(2), var2.transpose(-2, -1))
            var_correction = var_var + var_mu + mu_var

            return det_term + var_correction
