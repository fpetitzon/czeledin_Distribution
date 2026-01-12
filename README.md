# Czeledin Distribution

A Python implementation of the Czeledin distribution - a composite distribution combining a lognormal body with a Pareto tail, developed by SCOR actuaries for modeling heavy-tailed losses.

## Overview

The Czeledin distribution is designed for actuarial applications where you need to model data with:
- A lognormal distribution for the main body of data
- A heavy Pareto tail for extreme values
- Smooth transition (PDF continuity) between the two distributions

This is particularly useful for modeling insurance losses, where most claims follow a typical pattern (lognormal), but extreme/catastrophic events follow a different, heavier-tailed distribution (Pareto).

## Mathematical Definition

The Czeledin distribution is defined as:

```
f(x) = {
    lognormal(x; μ, σ)           if x < x_cross
    pareto(x; x_m, α)            if x >= x_cross
}
```

Where:
- `x_cross` is determined by the crossing quantile
- PDF continuity is enforced at `x_cross`
- `x_m = x_cross` (Pareto scale parameter)
- `α` is chosen to match PDF continuity: `α = x_cross * f_lognormal(x_cross)`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Example

```python
from main import CzeledinDistribution

# Create a distribution with mean=1000, std=500, crossing at 80th percentile
dist = CzeledinDistribution(mean=1000, std=500, crossing_quantile=0.8)

# Print distribution parameters
print(dist)

# Evaluate PDF and CDF
x = 1500
pdf_value = dist.pdf(x)
cdf_value = dist.cdf(x)
print(f"PDF({x}) = {pdf_value:.6f}")
print(f"CDF({x}) = {cdf_value:.6f}")

# Generate random samples
samples = dist.rvs(size=10000, random_state=42)

# Get quantiles
q95 = dist.ppf(0.95)
q99 = dist.ppf(0.99)
print(f"95th percentile: {q95:.2f}")
print(f"99th percentile: {q99:.2f}")
```

### Plotting

```python
import matplotlib.pyplot as plt

# Plot PDF and CDF
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
dist.plot(ax=axes[0])
dist.plot_cdf(ax=axes[1])
plt.show()

# Compare different crossing quantiles
from main import plot_comparison
fig, distributions = plot_comparison(
    mean=1000,
    std=500,
    crossing_quantiles=[0.7, 0.8, 0.9, 0.95]
)
plt.show()
```

### Running Examples

```bash
python main.py
```

This will generate three example plots:
1. `czeledin_single.png` - PDF and CDF of a single distribution
2. `czeledin_comparison.png` - Comparison of distributions with different crossing quantiles
3. `czeledin_samples.png` - Histogram of random samples vs theoretical PDF

## Parameters

### Input Parameters

- **mean** (float): Target mean of the distribution. The optimizer will attempt to match this, but the actual mean may differ due to the Pareto tail.
- **std** (float): Target standard deviation. Similar to mean, the actual std may differ.
- **crossing_quantile** (float): Quantile (0 < q < 1) where the distribution transitions from lognormal to Pareto. Common values: 0.8-0.95.

### Important Notes

1. **Higher crossing quantiles** (e.g., 0.95) result in:
   - Thinner Pareto tails
   - Lower Pareto shape parameter (α)
   - Higher variance compared to target

2. **Pareto shape parameter (α)**:
   - α > 1: Finite mean
   - α > 2: Finite variance
   - The implementation enforces α > 2.1 for stability
   - Lower crossing quantiles generally yield higher α values

3. **Actual vs Target Statistics**:
   - The actual mean typically matches the target well
   - The actual std may be higher than target due to the heavy Pareto tail
   - This is a fundamental property of heavy-tailed distributions
   - Lower crossing quantiles (more Pareto tail) → higher variance

## API Reference

### CzeledinDistribution Class

#### Methods

- `pdf(x)`: Probability density function
- `cdf(x)`: Cumulative distribution function
- `ppf(q)`: Percent point function (inverse CDF)
- `rvs(size, random_state)`: Generate random samples
- `plot(ax, n_points, show_crossing)`: Plot the PDF
- `plot_cdf(ax, n_points, show_crossing)`: Plot the CDF

#### Attributes

- `target_mean`: Input mean parameter
- `target_std`: Input std parameter
- `crossing_quantile`: Input crossing quantile
- `actual_mean`: Calculated mean of the composite distribution
- `actual_std`: Calculated std of the composite distribution
- `mu_ln`: Lognormal location parameter (μ)
- `sigma_ln`: Lognormal scale parameter (σ)
- `alpha_pareto`: Pareto shape parameter (α)
- `xm_pareto`: Pareto scale parameter (xₘ)
- `x_cross`: Value at the crossing point

### Utility Functions

- `plot_comparison(mean, std, crossing_quantiles, figsize)`: Compare multiple distributions with different crossing quantiles

## Examples Output

When you run `main.py`, you'll see output like:

```
CzeledinDistribution(mean=1000.00, std=500.00, crossing_quantile=0.80)
  Lognormal params: μ=6.8044, σ=0.0978
  Pareto params: xm=979.1401, α=2.8635
  Crossing point: x=979.1401
```

This shows:
- 80% of the distribution follows lognormal(μ=6.8044, σ=0.0978)
- 20% follows Pareto with shape α=2.8635
- Transition occurs at x=979.14

## Theory

### Why Combine Lognormal and Pareto?

1. **Lognormal**: Good for modeling typical multiplicative processes (e.g., regular insurance claims)
2. **Pareto**: Better for modeling extreme events with power-law behavior (e.g., catastrophic losses)
3. **Composite**: Captures both typical and extreme behavior in a single distribution

### Parameter Fitting

The implementation uses numerical optimization to find lognormal parameters (μ, σ) such that:
1. The composite distribution's mean approximates the target mean
2. The composite distribution's std approximates the target std
3. The Pareto shape parameter α > 2.1 (ensuring finite variance)
4. PDF continuity is maintained at the crossing point

## Applications

- **Insurance Loss Modeling**: Model both typical claims and catastrophic losses
- **Risk Analysis**: Capture fat-tailed risk distributions
- **Finance**: Model returns with heavy tails
- **Actuarial Science**: Pricing and reserving for extreme events

## Limitations

1. Cannot always match target mean and std exactly when using low crossing quantiles
2. Heavy Pareto tails naturally increase variance above the target
3. Optimization may take a few seconds for complex parameter combinations

## References

- Developed by SCOR actuaries for heavy-tailed loss modeling
- Combines principles from lognormal and Pareto distributions
- Uses PDF continuity matching for smooth transition

## License

This implementation is provided for educational and research purposes.
