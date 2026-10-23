# V0.2-02 候选特征目录

共 55 个候选标量。令 `B(r,c)=1[X(r,c)>=64]`，`I(R)=sum(B in R)`，`A=sum(B)`。

## 空间分布（27）

### 2×3 绝对密度（6）

行区为 `R1=[0:14]`、`R2=[14:28]`，列区为 `C1=[0:9]`、`C2=[9:19]`、`C3=[19:28]`。`z2x3_ij_density = I(Ri×Cj)/|Ri×Cj|`。字段为：

`z2x3_11_density`（上左）、`z2x3_12_density`（上中）、`z2x3_13_density`（上右）、`z2x3_21_density`（下左）、`z2x3_22_density`（下中）、`z2x3_23_density`（下右）。

### 3×3 绝对密度（9）

行、列区均为 `[0:9]`、`[9:19]`、`[19:28]`。`z3x3_ij_density=I(Ri×Cj)/|Ri×Cj|`。字段为：

`z3x3_11_density`、`z3x3_12_density`、`z3x3_13_density`、`z3x3_21_density`、`z3x3_22_density`、`z3x3_23_density`、`z3x3_31_density`、`z3x3_32_density`、`z3x3_33_density`。

### 3×3 相对占比（9）

字段对应上面 9 个区域，将公式改为 `z3x3_ij_relative=I(Ri×Cj)/max(A,1)`，表示整图前景落在该小区的比例。

### 空间对比（3）

令 `Dij=z3x3_ij_density`：

- `contrast_top_lr = D11-D13`；
- `contrast_diag = D11+D33-D13-D31`；
- `contrast_center_outer = D22-mean(D11,D12,D13,D21,D23,D31,D32,D33)`。

## 几何（5）

令前景包围框宽高为 `w,h`，前景数为 `A`，前景坐标均值为 `mean(c),mean(r)`：

- `aspect_ratio = w/h`；
- `horizontal_centroid = mean(c)/27`；
- `vertical_centroid = mean(r)/27`；
- `bbox_fill = A/(w*h)`；
- `foreground_ratio = A/784`。

## Sobel 方向（12）

原始灰度图计算 `gx=Sobel_x(X)`、`gy=Sobel_y(X)`、`m=sqrt(gx^2+gy^2)`，将方向分为 horizontal、diagonal45、vertical、diagonal135。对区域 Q 和方向 k：`share(Q,k)=sum(m_k in Q)/sum(m in Q)`。区域为 global、upper、lower，字段为：

`global_horizontal_gradient_share`、`global_diagonal45_gradient_share`、`global_vertical_gradient_share`、`global_diagonal135_gradient_share`；
`upper_horizontal_gradient_share`、`upper_diagonal45_gradient_share`、`upper_vertical_gradient_share`、`upper_diagonal135_gradient_share`；
`lower_horizontal_gradient_share`、`lower_diagonal45_gradient_share`、`lower_vertical_gradient_share`、`lower_diagonal135_gradient_share`。

边界模式为 `reflect`；区域梯度总量为零时四个 share 均为 0。

## 拓扑（3）

背景使用 4 邻域连通；接触边界的背景为外部背景，内部背景块为孔洞。字段为：

- `hole_count`：孔洞数；候选池原始值为 0–8，后续正式实验统一为 `0/1/2+`；
- `largest_hole_bbox_ratio`：最大孔洞面积 / 数字包围框面积；
- `largest_hole_vertical_position = (r_h-r_min)/h`；无孔洞为 `-1`。

## 扫描结构（8）

扫描线连续段数为 `runs(v)=1[v0=1]+sum(1[v(t-1)=0,v(t)=1])`。字段为：

- `horizontal_runs_top`：行 4、5、6 的 runs 均值；
- `horizontal_runs_middle`：行 13、14、15 的 runs 均值；
- `horizontal_runs_bottom`：行 22、23、24 的 runs 均值；
- `vertical_runs_left`：列 4、5、6 的 runs 均值；
- `vertical_runs_middle`：列 13、14、15 的 runs 均值；
- `vertical_runs_right`：列 22、23、24 的 runs 均值；
- `longest_horizontal_run`：所有行中最长连续前景段；
- `longest_vertical_run`：所有列中最长连续前景段。

候选池阶段只做有限值、单特征 MI、Spearman 冗余和 T64/T128 稳定性检查，没有自动选择最终组合。
