# Suzuki1 双侧成键关系与几何复核
独立研究分支 research/suzuki1-paired-geometry-v1，基于公开 RSAY d92c615。原论文和历史实验保留。
从授权私有备份读取 RSAY p0 与 Suzuki1 分子缓存。PG_SOURCE 指向同时含 rsay 和 suzuki1 的原私有根目录，PG_OUT 指向仓库外全新私有目录。仅加载哈希核验过的可信本地文件。Python 3.9.21、RDKit 2023.09.6、scikit-learn 1.6.1、xgboost 2.1.4、NumPy 1.26.4、SciPy 1.13.1。设置 OMP、MKL 和 OPENBLAS 线程数为 1。
冻结配置见 protocol.json，开发与校正、测试分开。受限记录、工作缓存及预测不进入 Git。
