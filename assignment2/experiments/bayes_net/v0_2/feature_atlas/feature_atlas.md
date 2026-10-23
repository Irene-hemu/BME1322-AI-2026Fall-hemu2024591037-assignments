# V0.2 H04 Feature Atlas

## 1. Common protocol

The final H04 representation uses 12 scalar features. Binary morphology uses `T=64`, with `B(r,c)=1[X(r,c)>=64]`; Sobel summaries use the original grayscale image. Continuous features are discretized with four training-fold quantile states (`Q=4`). `hole_count` is explicitly encoded as `0/1/2+`. The atlas figures show measurement locations on real MNIST images; they are explanatory examples, not additional measurements.

Figures: [spatial support](01_spatial_support.png), [direction and scans](02_direction_and_scans.png), [topology and bulge](03_topology_and_bulge.png).

## 2. Direction features: G, Tu, Tl

For Sobel responses `gx`, `gy`, let `m=sqrt(gx^2+gy^2)` and assign each pixel to one of four direction bins: horizontal, diagonal45, vertical, diagonal135. For region `Q` and bin `k`:

`share(Q,k) = sum(m_k in Q) / sum(m in Q)`; if the denominator is zero, the share is 0.

- `G — global_horizontal_gradient_share`：`share(global,horizontal)`. It measures the proportion of edge strength classified as horizontal over the whole image.
- `Tu — upper_horizontal_gradient_share`：`share(upper,horizontal)`, using rows `[0:14]`.
- `Tl — lower_horizontal_gradient_share`：`share(lower,horizontal)`, using rows `[14:28]`.

These are gradient-orientation summaries, not direct pen-stroke directions. Sobel sign and precise edge location are discarded; an upper/lower horizontal edge can contribute similarly whether it is an ink boundary or a stroke segment. G is related to Tu/Tl, while Tu and Tl preserve vertical position that G loses.

## 3. Scan structure: V, Ht, Hb

For a binary scan vector `v`, `runs(v)=1[v0=1]+sum_t 1[v(t-1)=0 and v(t)=1]`.

- `V — vertical_runs_middle`：mean `runs` over columns 13, 14, 15. It measures how many separated foreground segments the central vertical scans encounter.
- `Ht — horizontal_runs_top`：mean `runs` over rows 4, 5, 6.
- `Hb — horizontal_runs_bottom`：mean `runs` over rows 22, 23, 24.

These are crossing/run-count summaries. They retain the number of foreground entry segments on selected lines, not the exact crossing coordinates or curvature. Ht and Hb are location-specific; V measures central vertical continuity.

## 4. Hole structure: H, A

Background connectivity uses 4-neighbour components. Background touching the image border is external; enclosed background components are holes.

- `H — hole_count`：number of enclosed background components, collapsed to `0`, `1`, or `2+` in the final model.
- `A — largest_hole_bbox_ratio`：`largest_hole_area / (w*h)`, where `w,h` are the foreground bounding-box width and height. It is 0 when there is no hole.

H records topology; A records the relative size of the largest enclosed region. They are related because A is meaningful mainly when H is nonzero, which is why the final DAG includes `H→A`.

## 5. Stroke length: Rh, Rv

- `Rh — longest_horizontal_run`：maximum contiguous foreground length over all rows.
- `Rv — longest_vertical_run`：maximum contiguous foreground length over all columns.

They measure the longest horizontal and vertical connected scan segment. They do not identify its location. Rh can overlap with Ht/Hb, while Rv can overlap with V; the run-count features describe fragmentation and Rh/Rv describe the longest extent.

## 6. Local shape: U, L

`U — upper_lateral_bulge` and `L — lower_lateral_bulge` use the upper or lower half of the binary image. Valid foreground rows in each half are split into three groups. For each group, compute the median left and right foreground boundaries `L_t,L_m,L_b` and `R_t,R_m,R_b`. With full-image foreground-box width `w`:

`bulge = ((R_m-(R_t+R_b)/2) - ((L_t+L_b)/2-L_m)) / max(1,w)`.

U applies this to rows `[0:14]`; L applies to rows `[14:28]`. If a half has fewer than six valid rows, its value is 0. The value is positive when the middle boundary pattern is relatively right-expanding, and negative when the left-expanding component dominates.

U and L are signed, upper/lower contour summaries. They can represent coarse differences between upper and lower lateral shape, which explains their gain in H04, but they are not true pen-stroke curvature and do not explicitly encode “opening upward” or “opening downward”. They discard the detailed boundary trajectory and turning location. The final DAG uses `Tu→U` and `H→L`; these are probabilistic factorization choices, not causal claims.

## 7. Discretization and interpretation limits

All continuous H04 features use fold-local Q4 quantile cut points learned from the training fold. A continuous distinction survives only if it falls into a different quantile state. Therefore two images with different raw contours may share a state vector, and rare boundary patterns can be merged with common ones. This is central to interpreting collisions and the remaining 2/3/5 errors.
