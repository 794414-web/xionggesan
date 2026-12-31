# 熊哥三

哪吒 L · Q8B 的 openpilot / CarrotPilot 开发版。这里保存的是本地开发进度，**不是已通过实车验证的发布版**。请在隔离环境中研究和测试，不要直接覆盖车载服务或刷写固件。

## 获取完整项目

模型和部分动态库使用 Git LFS，源码树包含 Linux 相对符号链接。建议在支持符号链接的 Linux 文件系统上克隆：

```sh
git lfs install
git clone https://github.com/794414-web/xionggesan.git
cd xionggesan
git lfs pull
git lfs fsck
```

## 从哪里看代码

- [哪吒车型适配](../opendbc_repo/opendbc/car/neta/)：车型状态、控制器与雷达接口。
- [车机与感知](../selfdrive/experience/) · [导航服务](../selfdrive/carrot/) · [控制模块](../selfdrive/controls/)
- [观测工具及回归用例](../tools/tests/)：初始版本包含车况订阅、姿态、纵向执行观测、前车融合及 EPS 激活与退出的本地修改。

公开版本不附带设备凭据。可选 FTP 功能从 `OP_FTP_SERVER`、`OP_FTP_USERNAME`、`OP_FTP_PASSWORD` 读取配置，注册功能从 `OP_REGISTER_TOKEN` 读取令牌。未配置时不使用内置账号。不要把凭据、实车日志或个人行程提交到仓库。

保留 [上游项目说明与使用限制](../README.md) 和 [许可证](../LICENSE)。
