import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import fsolve, minimize
import warnings


class CzeledinDistribution:
    """
    Czeledin Distribution: A composite distribution combining lognormal and Pareto.

    This distribution uses a lognormal distribution below a crossing quantile
    and a Pareto distribution for the tail above the crossing quantile.

    Developed by SCOR actuaries for modeling heavy-tailed losses.

    Parameters:
    -----------
    mean : float
        Target mean of the distribution
    std : float
        Target standard deviation of the distribution
    crossing_quantile : float
        Quantile (between 0 and 1) where transition from lognormal to Pareto occurs
    """

    def __init__(self, mean, std, crossing_quantile):
        if mean <= 0:
            raise ValueError("Mean must be positive")
        if std <= 0:
            raise ValueError("Standard deviation must be positive")
        if not 0 < crossing_quantile < 1:
            raise ValueError("Crossing quantile must be between 0 and 1")

        self.target_mean = mean
        self.target_std = std
        self.crossing_quantile = crossing_quantile

        # Fit the distribution parameters
        self._fit_parameters()

    def _fit_parameters(self):
        """
        Fit the lognormal and Pareto parameters to match the target statistics.
        """
        # Use optimization to find lognormal parameters that, when combined with
        # the Pareto tail, produce the target mean and std

        def objective(params):
            mu_ln, sigma_ln = params

            # Ensure positive sigma
            if sigma_ln <= 0:
                return 1e10

            # Find crossing point
            x_cross = stats.lognorm.ppf(self.crossing_quantile,
                                       s=sigma_ln,
                                       scale=np.exp(mu_ln))

            # Match PDF continuity to find alpha
            f_ln_at_cross = stats.lognorm.pdf(x_cross, s=sigma_ln, scale=np.exp(mu_ln))
            alpha = x_cross * f_ln_at_cross

            # For finite mean and variance, we need alpha > 2
            # We'll enforce alpha > 2.1 as a minimum for reasonable behavior
            if alpha < 2.1:
                # Penalize alpha < 2.1
                penalty = 1000 * (2.1 - alpha)**2
            else:
                penalty = 0

            # Calculate actual statistics of composite distribution
            try:
                actual_mean, actual_std = self._compute_composite_statistics(
                    mu_ln, sigma_ln, x_cross, alpha, x_cross)

                # If mean or std is infinite or too large, penalize heavily
                if not np.isfinite(actual_mean) or actual_mean > self.target_mean * 100:
                    return 1e10 + penalty
                if not np.isfinite(actual_std) or actual_std > self.target_std * 100:
                    return 1e10 + penalty

                # Minimize squared relative errors
                # Weight std error more heavily to better match target std
                mean_error = ((actual_mean - self.target_mean) / self.target_mean)**2
                std_error = ((actual_std - self.target_std) / self.target_std)**2

                return mean_error + 2.0 * std_error + penalty
            except:
                return 1e10 + penalty

        # Initial guess: fit pure lognormal to mean and std
        cv = self.target_std / self.target_mean
        sigma_sq = np.log(1 + cv**2)
        mu = np.log(self.target_mean) - 0.5 * sigma_sq

        # Optimize
        from scipy.optimize import minimize
        result = minimize(objective, x0=[mu, np.sqrt(sigma_sq)],
                         method='Nelder-Mead',
                         options={'maxiter': 1000, 'xatol': 1e-6})

        if not result.success:
            warnings.warn("Optimization did not converge. Using initial guess.")
            self.mu_ln = mu
            self.sigma_ln = np.sqrt(sigma_sq)
        else:
            self.mu_ln, self.sigma_ln = result.x

        # Calculate final parameters
        self.x_cross = stats.lognorm.ppf(self.crossing_quantile,
                                         s=self.sigma_ln,
                                         scale=np.exp(self.mu_ln))

        f_ln_at_cross = stats.lognorm.pdf(self.x_cross,
                                          s=self.sigma_ln,
                                          scale=np.exp(self.mu_ln))

        self.alpha_pareto = self.x_cross * f_ln_at_cross
        self.xm_pareto = self.x_cross

        # Warn if alpha is still small
        if self.alpha_pareto <= 1:
            warnings.warn(f"Pareto shape parameter alpha={self.alpha_pareto:.3f} <= 1. "
                         "The tail has infinite mean. Consider using a higher crossing quantile.")
        elif self.alpha_pareto <= 2:
            warnings.warn(f"Pareto shape parameter alpha={self.alpha_pareto:.3f} <= 2. "
                         "The tail has infinite variance. Consider using a higher crossing quantile.")

        # Calculate actual mean and std of the composite distribution
        self._calculate_actual_statistics()

    def _compute_composite_statistics(self, mu_ln, sigma_ln, x_cross, alpha, xm):
        """Helper function to compute mean and std of composite distribution."""
        q = self.crossing_quantile

        # Lognormal part contribution to mean
        from scipy import integrate

        def x_times_pdf_ln(x):
            if x <= 0:
                return 0
            return x * stats.lognorm.pdf(x, s=sigma_ln, scale=np.exp(mu_ln))

        mean_ln_part, _ = integrate.quad(x_times_pdf_ln, 1e-10, x_cross, limit=100)

        # Pareto part contribution to mean
        if alpha > 1:
            mean_pareto = alpha * xm / (alpha - 1)
            mean_pareto_part = mean_pareto * (1 - q)
        else:
            return np.inf, np.inf

        actual_mean = mean_ln_part + mean_pareto_part

        # For std, calculate E[X^2]
        def x2_times_pdf_ln(x):
            if x <= 0:
                return 0
            return x**2 * stats.lognorm.pdf(x, s=sigma_ln, scale=np.exp(mu_ln))

        e_x2_ln_part, _ = integrate.quad(x2_times_pdf_ln, 1e-10, x_cross, limit=100)

        # Pareto part E[X^2]
        if alpha > 2:
            e_x2_pareto = alpha * xm**2 / (alpha - 2)
            e_x2_pareto_part = e_x2_pareto * (1 - q)
        else:
            return actual_mean, np.inf

        e_x2 = e_x2_ln_part + e_x2_pareto_part
        variance = e_x2 - actual_mean**2

        if variance < 0:
            return actual_mean, np.inf

        return actual_mean, np.sqrt(variance)

    def _calculate_actual_statistics(self):
        """Calculate the actual mean and variance of the composite distribution."""
        q = self.crossing_quantile

        # Lognormal part contribution
        # E[X | X < x_cross] * P(X < x_cross)
        mean_ln_truncated = self._truncated_lognormal_mean(0, self.x_cross)
        mean_contribution_ln = mean_ln_truncated * q

        # Pareto part contribution
        # E[X | X >= x_cross] * P(X >= x_cross)
        if self.alpha_pareto > 1:
            mean_pareto = self.alpha_pareto * self.xm_pareto / (self.alpha_pareto - 1)
            mean_contribution_pareto = mean_pareto * (1 - q)
        else:
            mean_contribution_pareto = np.inf

        self.actual_mean = mean_contribution_ln + mean_contribution_pareto

        # For variance, we need E[X^2]
        # This is more complex, so we'll use numerical integration
        from scipy import integrate

        def x_squared_pdf(x):
            return x**2 * self.pdf(x)

        try:
            e_x2, _ = integrate.quad(x_squared_pdf, 0, self.x_cross * 100, limit=100)
            self.actual_variance = e_x2 - self.actual_mean**2
            self.actual_std = np.sqrt(self.actual_variance)
        except:
            self.actual_variance = np.nan
            self.actual_std = np.nan

    def _truncated_lognormal_mean(self, a, b):
        """Calculate mean of truncated lognormal distribution between a and b."""
        from scipy import integrate

        def x_times_pdf(x):
            if x <= 0:
                return 0
            return x * stats.lognorm.pdf(x, s=self.sigma_ln, scale=np.exp(self.mu_ln))

        integral, _ = integrate.quad(x_times_pdf, max(a, 1e-10), b)
        prob = stats.lognorm.cdf(b, s=self.sigma_ln, scale=np.exp(self.mu_ln)) - \
               stats.lognorm.cdf(a, s=self.sigma_ln, scale=np.exp(self.mu_ln))

        return integral / prob if prob > 0 else 0

    def pdf(self, x):
        """
        Probability density function of the Czeledin distribution.

        Parameters:
        -----------
        x : float or array-like
            Value(s) at which to evaluate the PDF

        Returns:
        --------
        float or ndarray
            PDF value(s)
        """
        x = np.atleast_1d(x)
        result = np.zeros_like(x, dtype=float)

        # Lognormal part (x < x_cross)
        mask_ln = x < self.x_cross
        if np.any(mask_ln):
            result[mask_ln] = stats.lognorm.pdf(x[mask_ln],
                                                s=self.sigma_ln,
                                                scale=np.exp(self.mu_ln))

        # Pareto part (x >= x_cross)
        mask_pareto = x >= self.x_cross
        if np.any(mask_pareto):
            # Pareto PDF: f(x) = alpha * xm^alpha / x^(alpha+1)
            result[mask_pareto] = (self.alpha_pareto * self.xm_pareto**self.alpha_pareto /
                                   x[mask_pareto]**(self.alpha_pareto + 1))

        return result if result.shape[0] > 1 else result[0]

    def cdf(self, x):
        """
        Cumulative distribution function of the Czeledin distribution.

        Parameters:
        -----------
        x : float or array-like
            Value(s) at which to evaluate the CDF

        Returns:
        --------
        float or ndarray
            CDF value(s)
        """
        x = np.atleast_1d(x)
        result = np.zeros_like(x, dtype=float)

        # Lognormal part (x < x_cross)
        mask_ln = x < self.x_cross
        if np.any(mask_ln):
            result[mask_ln] = stats.lognorm.cdf(x[mask_ln],
                                                s=self.sigma_ln,
                                                scale=np.exp(self.mu_ln))

        # Pareto part (x >= x_cross)
        mask_pareto = x >= self.x_cross
        if np.any(mask_pareto):
            # Pareto CDF: F(x) = 1 - (xm/x)^alpha
            # But we need to scale it to start at crossing_quantile
            pareto_survival = (self.xm_pareto / x[mask_pareto])**self.alpha_pareto
            result[mask_pareto] = 1 - pareto_survival

        return result if result.shape[0] > 1 else result[0]

    def ppf(self, q):
        """
        Percent point function (inverse CDF) of the Czeledin distribution.

        Parameters:
        -----------
        q : float or array-like
            Quantile(s) between 0 and 1

        Returns:
        --------
        float or ndarray
            Value(s) at the given quantile(s)
        """
        q = np.atleast_1d(q)
        result = np.zeros_like(q, dtype=float)

        # Lognormal part (q < crossing_quantile)
        mask_ln = q < self.crossing_quantile
        if np.any(mask_ln):
            result[mask_ln] = stats.lognorm.ppf(q[mask_ln],
                                               s=self.sigma_ln,
                                               scale=np.exp(self.mu_ln))

        # Pareto part (q >= crossing_quantile)
        mask_pareto = q >= self.crossing_quantile
        if np.any(mask_pareto):
            # Pareto PPF: x = xm / (1-F)^(1/alpha)
            result[mask_pareto] = self.xm_pareto / (1 - q[mask_pareto])**(1/self.alpha_pareto)

        return result if result.shape[0] > 1 else result[0]

    def rvs(self, size=1, random_state=None):
        """
        Generate random variates from the Czeledin distribution.

        Parameters:
        -----------
        size : int
            Number of random variates to generate
        random_state : int or None
            Random seed for reproducibility

        Returns:
        --------
        ndarray
            Random variates
        """
        if random_state is not None:
            np.random.seed(random_state)

        # Generate uniform random variates and transform using PPF
        u = np.random.uniform(0, 1, size)
        return self.ppf(u)

    def plot(self, ax=None, n_points=1000, show_crossing=True):
        """
        Plot the PDF of the Czeledin distribution.

        Parameters:
        -----------
        ax : matplotlib axis, optional
            Axis to plot on. If None, creates new figure
        n_points : int
            Number of points for plotting
        show_crossing : bool
            Whether to show the crossing point with a vertical line

        Returns:
        --------
        matplotlib axis
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        # Generate x values
        x_max = self.ppf(0.999)
        x = np.linspace(1e-6, x_max, n_points)

        # Calculate PDF
        y = self.pdf(x)

        # Plot
        ax.plot(x, y, 'b-', linewidth=2, label='Czeledin PDF')

        if show_crossing:
            ax.axvline(self.x_cross, color='r', linestyle='--',
                      label=f'Crossing point (q={self.crossing_quantile})')

        ax.set_xlabel('x')
        ax.set_ylabel('Probability Density')
        ax.set_title(f'Czeledin Distribution\n'
                    f'Target: μ={self.target_mean:.2f}, σ={self.target_std:.2f}, '
                    f'Crossing q={self.crossing_quantile}')
        ax.legend()
        ax.grid(True, alpha=0.3)

        return ax

    def plot_cdf(self, ax=None, n_points=1000, show_crossing=True):
        """
        Plot the CDF of the Czeledin distribution.

        Parameters:
        -----------
        ax : matplotlib axis, optional
            Axis to plot on. If None, creates new figure
        n_points : int
            Number of points for plotting
        show_crossing : bool
            Whether to show the crossing point with a vertical line

        Returns:
        --------
        matplotlib axis
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))

        # Generate x values
        x_max = self.ppf(0.999)
        x = np.linspace(1e-6, x_max, n_points)

        # Calculate CDF
        y = self.cdf(x)

        # Plot
        ax.plot(x, y, 'g-', linewidth=2, label='Czeledin CDF')

        if show_crossing:
            ax.axvline(self.x_cross, color='r', linestyle='--',
                      label=f'Crossing point (q={self.crossing_quantile})')
            ax.axhline(self.crossing_quantile, color='r', linestyle=':', alpha=0.5)

        ax.set_xlabel('x')
        ax.set_ylabel('Cumulative Probability')
        ax.set_title(f'Czeledin Distribution CDF\n'
                    f'Target: μ={self.target_mean:.2f}, σ={self.target_std:.2f}')
        ax.legend()
        ax.grid(True, alpha=0.3)

        return ax

    def __repr__(self):
        return (f"CzeledinDistribution(mean={self.target_mean:.2f}, "
                f"std={self.target_std:.2f}, "
                f"crossing_quantile={self.crossing_quantile:.2f})\n"
                f"  Lognormal params: μ={self.mu_ln:.4f}, σ={self.sigma_ln:.4f}\n"
                f"  Pareto params: xm={self.xm_pareto:.4f}, α={self.alpha_pareto:.4f}\n"
                f"  Crossing point: x={self.x_cross:.4f}")


def plot_comparison(mean, std, crossing_quantiles, figsize=(15, 10)):
    """
    Plot multiple Czeledin distributions with different crossing quantiles.

    Parameters:
    -----------
    mean : float
        Target mean
    std : float
        Target standard deviation
    crossing_quantiles : list
        List of crossing quantiles to compare
    figsize : tuple
        Figure size
    """
    n_quantiles = len(crossing_quantiles)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    # PDF comparison
    ax_pdf = axes[0]
    # CDF comparison
    ax_cdf = axes[1]
    # Log-scale PDF
    ax_pdf_log = axes[2]
    # Q-Q plot style
    ax_tail = axes[3]

    colors = plt.cm.viridis(np.linspace(0, 0.9, n_quantiles))

    distributions = []
    for i, q in enumerate(crossing_quantiles):
        dist = CzeledinDistribution(mean, std, q)
        distributions.append(dist)

        x_max = dist.ppf(0.999)
        x = np.linspace(1e-6, x_max, 1000)

        # PDF
        y_pdf = dist.pdf(x)
        ax_pdf.plot(x, y_pdf, color=colors[i], linewidth=2,
                   label=f'q={q:.2f}')

        # CDF
        y_cdf = dist.cdf(x)
        ax_cdf.plot(x, y_cdf, color=colors[i], linewidth=2,
                   label=f'q={q:.2f}')

        # Log-scale PDF
        mask = y_pdf > 0
        ax_pdf_log.semilogy(x[mask], y_pdf[mask], color=colors[i],
                           linewidth=2, label=f'q={q:.2f}')

        # Tail comparison (survival function)
        y_sf = 1 - y_cdf
        mask = y_sf > 1e-10
        ax_tail.loglog(x[mask], y_sf[mask], color=colors[i],
                      linewidth=2, label=f'q={q:.2f}')

    # Format plots
    ax_pdf.set_xlabel('x')
    ax_pdf.set_ylabel('Probability Density')
    ax_pdf.set_title('PDF Comparison')
    ax_pdf.legend()
    ax_pdf.grid(True, alpha=0.3)

    ax_cdf.set_xlabel('x')
    ax_cdf.set_ylabel('Cumulative Probability')
    ax_cdf.set_title('CDF Comparison')
    ax_cdf.legend()
    ax_cdf.grid(True, alpha=0.3)

    ax_pdf_log.set_xlabel('x')
    ax_pdf_log.set_ylabel('Probability Density (log scale)')
    ax_pdf_log.set_title('PDF Comparison (Log Scale)')
    ax_pdf_log.legend()
    ax_pdf_log.grid(True, alpha=0.3)

    ax_tail.set_xlabel('x (log scale)')
    ax_tail.set_ylabel('Survival Function: P(X > x) (log scale)')
    ax_tail.set_title('Tail Comparison (Log-Log)')
    ax_tail.legend()
    ax_tail.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig, distributions


if __name__ == "__main__":
    print("=" * 70)
    print("CZELEDIN DISTRIBUTION - Implementation and Visualization")
    print("=" * 70)
    print("\nA composite distribution combining lognormal body with Pareto tail")
    print("Developed by SCOR actuaries for heavy-tailed loss modeling\n")

    # Example 1: Single distribution
    print("Example 1: Single Czeledin Distribution")
    print("-" * 70)
    mean = 1000
    std = 500
    crossing_q = 0.8

    dist = CzeledinDistribution(mean, std, crossing_q)
    print(dist)
    print()

    # Create plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    dist.plot(ax=axes[0])
    dist.plot_cdf(ax=axes[1])
    plt.savefig('czeledin_single.png', dpi=150, bbox_inches='tight')
    print("Saved: czeledin_single.png")
    plt.show()

    # Example 2: Compare different crossing quantiles
    print("\nExample 2: Comparing Different Crossing Quantiles")
    print("-" * 70)
    crossing_quantiles = [0.7, 0.8, 0.9, 0.95]

    fig, distributions = plot_comparison(mean, std, crossing_quantiles)
    plt.savefig('czeledin_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved: czeledin_comparison.png")
    plt.show()

    print("\nDistribution Details:")
    for dist in distributions:
        print(f"\nCrossing quantile: {dist.crossing_quantile:.2f}")
        print(f"  Crossing point: x = {dist.x_cross:.2f}")
        print(f"  Pareto shape (α): {dist.alpha_pareto:.4f}")
        print(f"  Actual mean: {dist.actual_mean:.2f} (target: {mean:.2f})")
        if not np.isnan(dist.actual_std):
            print(f"  Actual std: {dist.actual_std:.2f} (target: {std:.2f})")

    # Example 3: Generate random samples
    print("\n" + "=" * 70)
    print("Example 3: Random Sample Generation")
    print("-" * 70)
    dist = CzeledinDistribution(mean=1000, std=500, crossing_quantile=0.85)
    samples = dist.rvs(size=10000, random_state=42)

    print(f"Generated 10,000 random samples")
    print(f"Sample mean: {np.mean(samples):.2f} (target: {mean:.2f})")
    print(f"Sample std: {np.std(samples):.2f} (target: {std:.2f})")
    print(f"Sample median: {np.median(samples):.2f}")
    print(f"Sample 95th percentile: {np.percentile(samples, 95):.2f}")
    print(f"Sample 99th percentile: {np.percentile(samples, 99):.2f}")

    # Plot histogram with PDF overlay
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(samples, bins=100, density=True, alpha=0.6, color='skyblue',
            edgecolor='black', label='Sample histogram')

    x = np.linspace(0, np.percentile(samples, 99.5), 1000)
    ax.plot(x, dist.pdf(x), 'r-', linewidth=2, label='Theoretical PDF')
    ax.axvline(dist.x_cross, color='g', linestyle='--', linewidth=2,
              label=f'Crossing point')

    ax.set_xlabel('x')
    ax.set_ylabel('Density')
    ax.set_title('Czeledin Distribution: Sample Histogram vs Theoretical PDF')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig('czeledin_samples.png', dpi=150, bbox_inches='tight')
    print("Saved: czeledin_samples.png")
    plt.show()

    print("\n" + "=" * 70)
    print("All plots generated successfully!")
    print("=" * 70)
