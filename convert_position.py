import numpy as np

MAP_ORIGIN_X = 89608.61776988552
MAP_ORIGIN_Y = 43116.542553572915

# シミュレータ座標
x = 18.869
y = 59.440

# UTMへ戻す
utm_x = x + MAP_ORIGIN_X
utm_y = y + MAP_ORIGIN_Y

print(
    f"local=({x:.3f}, {y:.3f}) "
    f"utm=({utm_x:.3f}, {utm_y:.3f})"
)

# CSV読込
raw_data = np.loadtxt(
    "maps/traj_mincurv.csv",
    delimiter=",",
    skiprows=1
)

# x,y列
waypoints = raw_data[:, 1:3]

# 最近傍探索
target = np.array([utm_x, utm_y])

dists = np.linalg.norm(
    waypoints - target,
    axis=1
)

nearest_idx = np.argmin(dists)

print("\nNearest waypoint")
print("index =", nearest_idx)
print("distance =", dists[nearest_idx])

print("waypoint =", waypoints[nearest_idx])
print("csv line =", nearest_idx + 2)