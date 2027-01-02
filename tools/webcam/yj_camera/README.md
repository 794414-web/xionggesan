# Q8B · DECXIN 双摄画质预设

只想复用画质参数？下载 [yj-cam.conf](yj-cam.conf)，按[调校说明](画质优化说明.md)区分主摄与广角。
要在全新 Linux 设备上自动应用参数，再安装本目录的独立服务。克隆、构建或启动 OP 都不会自动安装它。

本包不依赖、启动或重启 OP，不修改模型、标定、采集格式或控车代码。它会改变摄像头实际输出，运行中的感知程序也会看到变化。请在停车、退出驾驶辅助并停止采集后操作。

## 安装前

- 需要 Linux、systemd、Bash 4+、`video` 组、`v4l-utils` 和两路兼容的 V4L2 摄像头。
- 核对主摄、广角的实际画面与 USB 端口，确认两路都有 `/dev/v4l/by-path/*-video-index0` 链接。不要照搬别人的设备编号。
- 两路都要支持[参数表](画质优化说明.md)所用控件及数值，特别是 `auto_exposure=3`。先查看 `v4l2-ctl -d /dev/videoN --list-ctrls-menus`（将 N 换成实际编号）。
- 如果已有同名服务、配置文件、脚本或安装快照，安装程序会拒绝覆盖。已有兼容守护程序的设备可单独比对配置，保留原有服务和角色映射。不要让两个程序同时写曝光参数。

## 全新安装

从仓库根目录进入本目录。最后一行仅为示例，**第一个参数为主摄，第二个为广角**。

```bash
cd tools/webcam/yj_camera
v4l2-ctl --list-devices
ls -l /dev/v4l/by-path/
sudo ./install.sh /dev/video2 /dev/video4
```

安装脚本接受设备路径或编号，按 USB 端口保存映射和安装前的六项控件值到本机 `/var/lib/yj-camera/original`，然后启用并启动 `yj-cam-ctrl.service`。不要交换两路 USB 端口或直接替换镜头。

| 文件 | 安装位置 | 用途 |
| --- | --- | --- |
| [yj-cam.conf](yj-cam.conf) | `/etc/yj-cam.conf` | 昼夜参数，修改后需重启本守护服务 |
| [yj-cam.mode](yj-cam.mode) | `/etc/yj-cam.mode` | `auto`、`day` 或 `night` |
| [yj_cam_ctrl.sh](yj_cam_ctrl.sh) | `/usr/local/bin/yj_cam_ctrl.sh` | 每 5 秒读取模式与控件，发现差异才写入 |
| [yj-cam-ctrl.service](yj-cam-ctrl.service) | `/etc/systemd/system/yj-cam-ctrl.service` | 仅启动画质守护，不拉起其他服务 |

## 切换与确认

`auto` 按系统本地时钟切换：07:00（含）至 17:00（不含）为白天，其余为夜间，不会检测隧道或环境光。

```bash
# 只切换模式时不用重启。将 auto 换成 day 或 night 可固定档位。
echo auto | sudo tee /etc/yj-cam.mode
# 仅在修改 /etc/yj-cam.conf 后执行：
sudo systemctl restart yj-cam-ctrl.service
journalctl -u yj-cam-ctrl.service -n 20 --no-pager
```

服务运行不代表驱动接受了所有数值。将下方设备路径分别换成两路实际节点，读取控件并对照[参数表](画质优化说明.md)。

```bash
v4l2-ctl -d /dev/video2 --get-ctrl=brightness,gamma,gain,contrast,backlight_compensation,auto_exposure
```

## 卸载和恢复

如有自定义修改，先另存配置。保持原来的两路摄像头连接在原端口，在本目录执行 `sudo ./uninstall.sh`。该脚本停用守护，写回安装前保存的六项控件并移除本包文件。设备不在或写回命令失败时会保留快照，接回原设备后重试。不会还原本包未管理的设置，也不能保证设备断电后仍保留这些数值。
