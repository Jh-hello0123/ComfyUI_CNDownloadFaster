# ComfyUI_CNDownloadFaster

ComfyUI 国内网络环境一键安装与配置脚本，**纯 Python 标准库**，无需预先安装任何第三方包。

面向国内下载慢、GitHub/HuggingFace/PyPI 经常连不上的情况，把安装、依赖、插件、模型下载和启动配置串成一条可分步重跑的流程。

## 特性

- **多源加速与自动回退**
  - PyPI：清华 / 阿里 / USTC / 腾讯 / 华为云镜像，全失败后回退官方 PyPI
  - PyTorch：上交 / 南大 CUDA 镜像，按驱动 CUDA 版本自动匹配 `cu126` / `cu128` / `cu130` / `cu132`
  - GitHub：gh-proxy、wget.la、ghfast.top、ghproxy.net、gitclone.com 多代理依次尝试，支持 `PLUGIN_BACKUPS` 自定义备份源
  - HuggingFace：hf-mirror.com 与 huggingface.co 互备
  - 模型下载：优先 ModelScope CLI，失败可回退 HF 镜像
- **低显存友好**：显存 ≤ 8GB 自动加 `--lowvram --cuda-malloc`
- **防踩坑**：文件头 / 大小 / SHA256 校验、断点续传、torch 版本锁定、venv 隔离、不完整的克隆目录自动移走重命名
- **共享目录**：自动配置 `extra_model_paths.yaml` 指向共享 `models/input/output`，并生成 `run_comfyui.bat`
- **可分步执行**：`gpu / venv / comfy / torch / deps / nodes / assets / models / config / launch` 任意单步重跑

## 快速开始

```bash
# 首次进入交互向导，逐项确认并保存 config.json
python comfyui_cn_setup.py config

# 按 config.json 跑全流程
python comfyui_cn_setup.py all

# 载入内置「血泪史」示例预设（9 个常用插件 + DWPose / isnetis 资源）再逐项改
python comfyui_cn_setup.py config --preset xueshi

# 非交互指定配置
python comfyui_cn_setup.py all --no-input --set ROOT=D:/ComfyUI --set PLUGINS=[]

# 只重跑某一步
python comfyui_cn_setup.py torch
python comfyui_cn_setup.py launch
```

完整参数说明运行 `python comfyui_cn_setup.py --help`。

## 配置

脚本同目录的 `config.json` 保存全部配置项（首次向导自动生成）。也可用 `--config` 指定独立配置文件、`--set KEY=VALUE` 临时覆盖、`--no-save` 只本次生效。

## 杂

本来想叫"真寻下载器"的，但怕大家以为下的是绪山真寻而不是 ComfyUI，所以算了（ber）<br>
致敬"真寻太可爱了，它应该用更好的模型！"的测试节点

## License

MIT
