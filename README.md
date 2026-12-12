# 等高圆柱环境中的路径与轨迹规划

在 20 m × 20 m × 5 m 的空间内，从 (1, 2, 0) 到 (18, 18, 3) 规划一条折线路径，再生成按时间顺序经过每个路径点的二阶连续轨迹。默认采用 100 个圆柱、随机种子 42，要求与柱面保持 **严格大于 0.20 m** 的净距。

## 运行

使用带桌面图形后端的 Python，推荐 Python 3.10 或更新版本。若已安装 NumPy 和 Matplotlib，克隆后可直接运行 `python main.py`。新环境可按以下步骤安装依赖。

```bash
git clone https://github.com/hushengjie302-sketch/robot-path-trajectory-planning.git
cd robot-path-trajectory-planning
python -m pip install -r requirements.txt
python main.py
```

在以 `python3` 为命令名的系统上，将上述 `python` 替换为 `python3`。程序在同一次 `plt.show()` 中打开两个窗口。第一张图包括三维路径和带安全区的俯视图。第二张图显示 x、y、z 随时间的变化，空心圆为原路径点。部分 IDE 会将两个窗口显示在图形面板的不同标签中。找不到常见中文字体时，图中的标签自动切换为英文。

| 操作 | 命令 |
| --- | --- |
| 保存图、路径点、轨迹和地图，无需显示器 | `python main.py --save results --no-show` |
| 尝试其他密度或地图 | `python main.py --count 150 --seed 0` |
| 运行 10 项测试 | `python -m unittest -v` |
| 复现计时、余量对照和 400 个场景 | `python benchmark.py --out results` |

保存的 `waypoints.csv` 和 `trajectory.csv` 列顺序为 t、x、y、z，单位为秒与米。`cylinders.csv` 记录圆心横纵坐标、高度与物理半径。随机地图可能覆盖起点或终点，程序会说明原因并退出，不会悄悄移走障碍物或改变种子。

## 方法和复核

- `flight_environment.py` 兼容[课程框架](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project/tree/df1f00bc4cf181ea460a6118b5ce0a768843267c)的环境接口、随机数顺序和碰撞判据。圆柱半径为 0.1 至 0.3 m，高度均为 5 m。原始柱体互不重叠，膨胀后的禁区可以重叠。
- `path_planner.py` 用解析公切线和可通过的边界圆弧构建图。先考虑遮挡直线的圆柱，再逐轮加入挡住候选路线的圆柱。自写 A* 搜索后，以切线交点替代圆弧，复检每条线段对全图的净距。默认设计余量为 5 mm，单段转角上限为 18 度。按水平累计弧长分配高度，返回 N × 3 数组。该降维只适用于贯穿全高的障碍物。
- `trajectory_generator.py` 对相邻段使用相同的节点速度和零节点加速度。五次 Bézier 控制点受圆柱支撑半平面及空间边界约束。凸包性质给出整段净距下界。速度与加速度的时间分配参数不代表硬约束。
- `metrics.py` 通过距离平方的驻点独立估计连续曲线的最小净距，并检查拼接误差。`grid_baseline.py` 实现 0.25 m 八邻域网格 A* 和可见子序列简化。`plots.py` 负责绘图。`benchmark.py` 将对照结果分别写入 `timing.csv`、`margin.csv` 和 `scenes.csv`。
- 默认场景得到 8 个路径点，折线长度约 23.589225 m，折线净距 0.205 m。轨迹持续约 19.738747 s，控制点给出的净距下界为 0.200500 m，驻点法估计的最小净距约 0.204946 m。离散化和正设计余量会使折线略长于允许相切的理想路径。
- 计时统计路径搜索和轨迹构造，包含各自的安全检查，排除建图前的随机环境生成、单独计算的质量下界、独立诊断、绘图与文件读写。每次运行的耗时会随设备和负载变化。

路径与轨迹算法用 Python 和 NumPy 实现，未调用现成规划器。切线图的几何背景可参阅 [Liu 与 Arimoto](https://doi.org/10.1177/027836499201100409)。
