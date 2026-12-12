# Clustering: correlations and redshifts

`torchsky.catalogs` counts weighted pairs in angular annuli with the same exact
zone index as the crossmatch, and builds two-point correlations and clustering
redshifts on those counts. Only angular scales enter, so no fiducial cosmology
is assumed.

| Task | Entry point |
|---|---|
| Weighted pair counts in annuli, per region pair | [`angular_pair_counts`](../reference/catalogs.md#torchsky.catalogs.angular_pair_counts) |
| Cross-correlation with randoms of the second sample (Davis-Peebles) | [`angular_cross_correlation`](../reference/catalogs.md#torchsky.catalogs.angular_cross_correlation) |
| Autocorrelation (Landy-Szalay) | [`angular_auto_correlation`](../reference/catalogs.md#torchsky.catalogs.angular_auto_correlation) |
| Redshift distribution of a sample from its clustering with a reference | [`clustering_redshift`](../reference/catalogs.md#torchsky.catalogs.clustering_redshift) |

## Pair Counts

Bin `k` holds pairs with `edges[k] <= theta < edges[k + 1]`, weighted by
`w_left[i] * w_right[j]` and optionally by `(theta / edges[0]) ** -p`.
`same=True` counts ordered pairs of one sample without `i == j`. Counts are
float64, linear in the weights, and keep the autograd graph, so a weighted
sample such as pixel centres carrying a model's mass in a redshift bin can be
differentiated through.

<!-- docs: run -->
```python
import torch

from torchsky.catalogs import angular_pair_counts

d = torch.float64
ra = torch.tensor([10.0, 10.0 + 30 / 3600, 10.0 + 90 / 3600], dtype=d)
dec = torch.zeros(3, dtype=d)
counts = angular_pair_counts(ra, dec, ra, dec, [10.0, 45.0, 120.0], same=True)
# separations 30", 60" and 90": one pair in [10, 45), two in [45, 120), each counted twice
# (keep separations off the bin edges: round-off decides which side a pair falls)
assert counts.tolist() == [2.0, 4.0]
```

`left_label` and `right_label` (integers in `[0, n_left_labels)` and
`[0, n_right_labels)`) split the counts by sample in one pass over the pairs and
add leading axes `[n_left_labels, n_right_labels, ...]`, each only when given.

## Jackknife Regions

`region_of(lon, lat)` returns an integer label in `[0, n_regions)` for every row.
Counts are then kept per (left region, right region), and the leave-one-region-out
estimate drops every pair that touches the region, from every sample, exactly
as recomputing without its points. The correlation results carry the
`jackknife` estimates and their covariance.

## Clustering Redshifts

For each reference slice `z_edges[k] <= z < z_edges[k + 1]`,
[`clustering_redshift`](../reference/catalogs.md#torchsky.catalogs.clustering_redshift)
cross-correlates the slice with the unknown sample over one annulus (randoms of
the unknown sample, so the reference selection needs none) and, with reference
randoms, autocorrelates the slice. In the Limber approximation, for top-hat
slices of width `dz`,

\[
w_{ur} = n_u(z)\, b_u\, b_r\, A(z), \qquad w_{rr} = b_r^2\, A(z) / \Delta z,
\qquad \frac{w_{ur}}{\sqrt{\Delta z\, w_{rr}}} = n_u(z)\, b_u(z) \sqrt{A(z)},
\]

where \(A(z)\) is the matter clustering projected onto the annulus. The
reference bias cancels and slices may differ in width; \(b_u(z)\sqrt{A(z)}\) is
smooth and belongs to a nuisance model, for example a power law in \(1 + z\).
References: Newman (2008), Menard et al. (2013), Schmidt et al. (2013).

`unknown_label` splits the unknown sample into tomographic bins that share the
randoms and one pass over the pairs: every (reference slice, bin) pair count
comes from a single search, so `amplitude` is `[n_unknown_labels, n_z]` and the
jackknife covariance spans all bins, as needed when bins share references.
