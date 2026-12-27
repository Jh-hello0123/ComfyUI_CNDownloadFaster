import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# ===== 默认兜底模板（不含本机私有路径）；优先读 config.json / --config / --set，首次 all 或 config 进入向导 =====
DEFAULT_YAML_MAP = {
    "checkpoints": "checkpoints",
    "diffusion_models": "diffusion_models",
    "unet": "diffusion_models",
    "text_encoders": "text_encoders",
    "clip": "text_encoders",
    "vae": "vae",
    "loras": "loras",
    "controlnet": "controlnet",
    "ipadapter": "ipadapter",
    "clip_vision": "clip_vision",
}
DEFAULTS = {
    "ROOT": "",  # ComfyUI 上级目录（装到 <ROOT>/ComfyUI）；留空自动用脚本所在目录
    "SHARED": "",  # 共享 models/input/output 根目录；留空自动用 <ROOT>/Shared
    "VENV_PATH": "",  # 手动指定 venv 目录；留空自动探测
    "BASE_PYTHON": [],  # 建 venv 的解释器，如 ["py","-3.12"]；留空用当前 Python，找不到自动回退当前解释器/python
    "GPU_INDEX": -1,  # 显卡序号（从 0 起）；-1 自动选显存最大的一张
    "MODELSCOPE_CMD": ["modelscope"],  # 列表或完整路径字符串
    "MODELSCOPE_TIMEOUT": 3600,  # 秒；0 表示不限
    "TORCH_VERSION": "2.16.0",  # 按自己需求改
    "TORCHVISION_VERSION": "",  # 留空/auto 自动从 cu 镜像装配套版；off 不装
    "TORCHAUDIO_VERSION": "",  # 留空/auto 自动从 cu 镜像装配套版；off 不装
    "CUDA_TAGS": [["12.6", "cu126"], ["12.8", "cu128"], ["13.0", "cu130"], ["13.2", "cu132"]],
    "COMFYUI_REPO": "https://github.com/Comfy-Org/ComfyUI.git",
    "COMFYUI_BRANCH": "",  # ComfyUI 分支/tag；留空默认分支
    "COMFYUI_MANAGER_SPEC": "comfyui-manager>=4.2.1",  # clear 可跳过安装 Manager
    "PLUGINS": [],  # [目录名, 仓库URL, 分支(可省)]；默认空只装本体，可用 --preset xueshi 载入血泪史示例
    "ASSETS": [],  # [插件目录名, 插件内相对路径, URL1, URL2...]；{hf} 自动展开 HF 镜像；插件未装自动跳过
    "PLUGIN_BACKUPS": {},  # {"插件目录名": ["gitcode/gitee URL", ...]}，由用户自填
    "ISNETIS_URL": "",  # 可选；仅当 ComfyUI-Unblend 已存在且此项非空时下载
    "YAML_MAP": dict(DEFAULT_YAML_MAP),  # {ComfyUI模型键: models下相对目录}，MODEL_KINDS 自动派生
    "GIT_CMD": ["git"],  # git 命令或完整路径，如 ["C:\\Program Files\\Git\\cmd\\git.exe"]
    "MODELS": [],  # [ModelScope仓库, 仓库内路径, models子目录, 文件名[, HF仓库或URL[, sha256]]]
    "ONNXRUNTIME_SPEC": "onnxruntime-gpu",  # clear 跳过
    "ONNX_REQUIRE_GPU": True,  # False 则 onnxruntime 缺 CUDA 时只警告
    "OPENCV_VERSION": "4.11.0.86",  # clear 跳过
    "EXTRA_ARGS": ["--enable-manager"],
    "AUTO_LOWVRAM": True,
    "PIP_ALLOW_OFFICIAL": True,  # 国内 PyPI 镜像全部失败/缺包后，回退 https://pypi.org/simple 兜底
}
KINDS = {
    "ROOT": "path", "SHARED": "path", "VENV_PATH": "path_opt",
    "BASE_PYTHON": "argv", "GPU_INDEX": "int",
    "MODELSCOPE_CMD": "argv", "MODELSCOPE_TIMEOUT": "int",
    "PLUGINS": "plugins", "ASSETS": "assets", "PLUGIN_BACKUPS": "backups", "ISNETIS_URL": "str_opt",
    "YAML_MAP": "str_dict", "GIT_CMD": "argv", "MODELS": "models",
    "TORCH_VERSION": "str", "TORCHVISION_VERSION": "str_opt", "TORCHAUDIO_VERSION": "str_opt",
    "CUDA_TAGS": "cuda_tags", "COMFYUI_REPO": "str", "COMFYUI_BRANCH": "str_opt", "COMFYUI_MANAGER_SPEC": "str_opt",
    "ONNXRUNTIME_SPEC": "str_opt", "ONNX_REQUIRE_GPU": "bool", "OPENCV_VERSION": "str_opt",
    "EXTRA_ARGS": "argv", "AUTO_LOWVRAM": "bool", "PIP_ALLOW_OFFICIAL": "bool",
}
REQUIRED = ["ROOT", "SHARED", "BASE_PYTHON", "GPU_INDEX", "MODELSCOPE_CMD", "MODELSCOPE_TIMEOUT", "TORCH_VERSION", "CUDA_TAGS", "COMFYUI_REPO"]
HINTS = {
    "ROOT": r"ComfyUI 上级目录，如 D:\ComfyUI_Manual；当前为自动推导值，建议确认或输入自己的路径",
    "SHARED": r"共享模型与输入输出目录（存 models/input/output），如 D:\Comfy-Desktop\ComfyUI-Shared",
    "BASE_PYTHON": '示例: py -3.12 或 python3.12；找不到时会自动回退当前解释器 / python',
    "GPU_INDEX": "-1 自动选显存最大的一张；多卡也可手动填 0/1",
    "PLUGINS": '可选（默认空=不装插件）。JSON: [["目录名","仓库URL","分支"],["目录名","仓库URL"]] 或简写 名称=URL,名称2=URL2；载入血泪史示例: python comfyui_cn_setup.py config --preset xueshi',
    "ASSETS": '可选插件资源：[插件目录名, 插件内路径, URL...]；插件目录不存在自动跳过。{hf} 代表 HF 镜像前缀；不需要回车/clear',
    "ISNETIS_URL": '可选模板: https://hf-mirror.com/skytnt/anime-seg/resolve/main/isnetis.onnx （仅当 ComfyUI-Unblend 目录存在时生效；不需要 clear）',
    "MODELS": '示例: [["Comfy-Org/Qwen-Image_ComfyUI","split_files/vae/qwen_image_vae.safetensors","vae","qwen_image_vae.safetensors","Comfy-Org/Qwen-Image_ComfyUI"]]；没有就回车跳过',
    "PLUGIN_BACKUPS": '示例: comfyui_controlnet_aux=https://gitcode.com/gh_mirrors/co/comfyui_controlnet_aux.git  或  {"插件名":["URL1","URL2"]}；没有就回车跳过',
    "YAML_MAP": 'JSON 对象 {ComfyUI键: models下目录}，可加自定义映射如 {"embeddings":"embeddings"}；MODEL_KINDS 自动扩展',
    "GIT_CMD": 'git 命令或路径，如 git 或 "C:\\Program Files\\Git\\cmd\\git.exe"；clear 恢复 git',
    "CUDA_TAGS": "示例: 12.6=cu126,13.2=cu132",
    "MODELSCOPE_CMD": '示例: modelscope 或 "C:\\Python312\\Scripts\\modelscope.exe"',
    "EXTRA_ARGS": "示例: --enable-manager --lowvram ；不需要可 clear",
    "PIP_ALLOW_OFFICIAL": "true/false：国内源缺包或失败全试完后回退官方 PyPI；comfyui-workflow-templates 等新包国内同步常滞后，建议 true",
    "TORCHVISION_VERSION": "留空或 auto 自动从 cu 镜像装配套版（推荐）；也可填具体版本号如 0.29.2；off 表示不装",
    "TORCHAUDIO_VERSION": "留空或 auto 自动从 cu 镜像装配套版（推荐）；也可填具体版本号如 2.11.1；off 表示不装",
}
CONFIG_NAME = "config.json"
PRESETS = {
    "xueshi": {
        "PLUGINS": [
            ["ComfyUI-GGUF", "https://github.com/city96/ComfyUI-GGUF.git", ""],
            ["comfyui_controlnet_aux", "https://github.com/Fannovel16/comfyui_controlnet_aux.git", ""],
            ["ComfyUI_IPAdapter_plus", "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git", ""],
            ["ComfyUI_LayerStyle", "https://github.com/chflame163/ComfyUI_LayerStyle.git", ""],
            ["ComfyUI_LayerStyle_Advance", "https://github.com/chflame163/ComfyUI_LayerStyle_Advance.git", ""],
            ["ComfyUI-Unblend", "https://github.com/LatentDesireAI/ComfyUI-Unblend.git", ""],
            ["ComfyUI-Custom-Scripts", "https://github.com/pythongosssss/ComfyUI-Custom-Scripts.git", ""],
            ["cg-use-everywhere", "https://github.com/chrisgoringe/cg-use-everywhere.git", ""],
            ["Comfyui-Memory_Cleanup", "https://github.com/LAOGOU-666/Comfyui-Memory_Cleanup.git", ""],
        ],
        "ASSETS": [
            ["comfyui_controlnet_aux", "ckpts/yzd-v/DWPose/yolox_l.onnx", "{hf}/yzd-v/DWPose/resolve/main/yolox_l.onnx"],
            ["comfyui_controlnet_aux", "ckpts/yzd-v/DWPose/dw-ll_ucoco_384.onnx", "{hf}/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx"],
        ],
        "ISNETIS_URL": "https://hf-mirror.com/skytnt/anime-seg/resolve/main/isnetis.onnx",
    },
}

GIT = ["git"]
PLUGINS = []
ASSETS = []
YAML_MAP = list(DEFAULT_YAML_MAP.items())
MODEL_KINDS = sorted(set(DEFAULT_YAML_MAP.values()))
COMFYUI_BRANCH = ""
PY_MIN = (3, 10)
PY_MAX = (3, 14)
PIP_MIRRORS = [
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.mirrors.ustc.edu.cn/simple/",
    "https://mirrors.cloud.tencent.com/pypi/simple",
    "https://repo.huaweicloud.com/repository/pypi/simple",
]
OFFICIAL_PYPI = "https://pypi.org/simple"
PIP_ALLOW_OFFICIAL = True
TORCH_MIRRORS = [
    "https://mirror.sjtu.edu.cn/pytorch-wheels/{cu}",
    "https://mirrors.nju.edu.cn/pytorch/whl/{cu}",
    "https://download.pytorch.org/whl/{cu}",
]
HF_MIRRORS = ["https://hf-mirror.com", "https://huggingface.co"]
GH_PREFIXES = ["https://gh-proxy.com/", "https://wget.la/", "https://ghfast.top/", "https://ghproxy.net/"]
TORCH_DEP_CODE = (
    "import importlib.metadata as m,re\n"
    "ds={(d.metadata.get('Name') or '').lower(): d for d in m.distributions()}\n"
    "seen=set()\n"
    "for p in ('torch','torchvision','torchaudio'):\n"
    "    for x in (ds[p].requires or []) if p in ds else []:\n"
    "        if not re.search(r'extra\\s*==', x) and x not in seen: seen.add(x); print(x)\n"
)
TORCH_META_CODE = (
    "import importlib.metadata as m\n"
    "for d in m.distributions():\n"
    "    n=(d.metadata.get('Name') or '').lower()\n"
    "    if n in ('torch','torchvision','torchaudio'): print(f'{n}={d.version}')\n"
)
_GPU = None
_MS_VER = None
VENV = None
VENV_PY = None


ANSI = {
    "reset": "\033[0m", "bold": "\033[1m",
    "red": "\033[91m", "green": "\033[92m", "yellow": "\033[93m",
    "magenta": "\033[95m", "cyan": "\033[96m", "gray": "\033[90m",
}


def _enable_win_vt():
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def _init_color():
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        _enable_win_vt()
        return True
    if not sys.stdout.isatty():
        return False
    _enable_win_vt()
    return True


_USE_COLOR = _init_color()


def ctext(text, color="cyan", bold=False):
    s = str(text)
    if not _USE_COLOR or color not in ANSI:
        return s
    code = ANSI[color] + (ANSI["bold"] if bold else "")
    return f"{code}{s}{ANSI['reset']}"


def say(*msg):
    print(ctext("[comfy]", "cyan", bold=True), *msg, flush=True)


def ok(*msg):
    print(ctext("[comfy]", "green", bold=True), ctext(" ".join(str(m) for m in msg), "green"), flush=True)


def warn(*msg):
    print(ctext("[comfy]", "yellow", bold=True), ctext(" ".join(str(m) for m in msg), "yellow"), flush=True)


def err(*msg):
    print(ctext("[comfy]", "red", bold=True), ctext(" ".join(str(m) for m in msg), "red", bold=True), file=sys.stderr, flush=True)


def is_missing(v):
    if v is None:
        return True
    if isinstance(v, str):
        return not v.strip()
    if isinstance(v, (list, dict)):
        return len(v) == 0
    return False


def parse_value(key, raw):
    k = KINDS[key]
    if k in ("path", "str", "path_opt", "str_opt"):
        return str(raw).strip()
    if k == "int":
        if isinstance(raw, bool):
            raise ValueError("需要整数")
        return int(str(raw).strip())
    if k == "bool":
        if isinstance(raw, bool):
            return raw
        b = str(raw).strip().lower()
        if b in ("1", "true", "yes", "y", "on", "是"):
            return True
        if b in ("0", "false", "no", "n", "off", "否"):
            return False
        raise ValueError("布尔值请输入 true/false")
    if k == "argv":
        if isinstance(raw, (list, tuple)):
            return [str(x) for x in raw]
        s = str(raw).strip()
        if s.lower() in ("auto", "default"):
            return []
        if s.startswith("["):
            v = json.loads(s)
            if not isinstance(v, list):
                raise ValueError("需要 JSON 数组")
            return [str(x) for x in v]
        out = []
        for tok in shlex.split(s, posix=False):
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
                tok = tok[1:-1]
            out.append(tok)
        return out
    if k == "cuda_tags":
        if isinstance(raw, str):
            s = raw.strip()
            if s.startswith("["):
                v = json.loads(s)
            else:
                v = []
                for part in s.split(","):
                    if not part.strip():
                        continue
                    a, sep, b = part.partition("=")
                    if not sep:
                        raise ValueError("格式: 12.6=cu126,12.8=cu128")
                    v.append([a.strip(), b.strip()])
        else:
            v = raw
        if not isinstance(v, list):
            raise ValueError("需要列表")
        out = []
        for it in v:
            if not isinstance(it, (list, tuple)) or len(it) != 2:
                raise ValueError("每项格式: [驱动CUDA, cu标签]")
            out.append([str(it[0]), str(it[1])])
        return out
    if k == "models":
        v = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(v, list):
            raise ValueError("需要 JSON 数组")
        out = []
        for e in v:
            if not isinstance(e, (list, tuple)) or len(e) not in (4, 5, 6):
                raise ValueError("每条模型需 4~6 个字符串")
            out.append([str(x) for x in e])
        return out
    if k == "backups":
        if isinstance(raw, str):
            s = raw.strip()
            if s.startswith("{"):
                v = json.loads(s)
            elif not s:
                v = {}
            else:
                v = {}
                for seg in s.split(","):
                    if not seg.strip():
                        continue
                    name, sep, urls = seg.partition("=")
                    if not sep or not name.strip():
                        raise ValueError("格式: 插件名=URL1|URL2 或 JSON 对象")
                    v[name.strip()] = [u.strip() for u in urls.split("|") if u.strip()]
        else:
            v = raw
        if not isinstance(v, dict):
            raise ValueError("需要 JSON 对象")
        out = {}
        for name, urls in v.items():
            if isinstance(urls, str):
                urls = [urls]
            out[str(name)] = [str(u) for u in urls if str(u).strip()]
        return out
    if k == "plugins":
        v = json.loads(raw) if isinstance(raw, str) and raw.strip().startswith("[") else raw
        if isinstance(v, str):
            v = [s.strip() for s in re.split(r"[,;]", v) if s.strip()]
        if not isinstance(v, list):
            raise ValueError("PLUGINS 需 JSON 数组，或 名称=URL,名称2=URL2")
        out, seen = [], set()
        for e in v:
            name, repo, branch = "", "", ""
            if isinstance(e, str):
                s = e.strip()
                if "=" in s and not s.startswith(("http://", "https://", "git@")):
                    name, _, s = s.partition("=")
                    name = name.strip()
                repo = s.strip()
            elif isinstance(e, dict):
                repo = str(e.get("repo") or e.get("url") or "").strip()
                name = str(e.get("name") or "").strip()
                branch = str(e.get("branch") or "").strip()
            elif isinstance(e, (list, tuple)) and len(e) in (1, 2, 3):
                if len(e) == 1:
                    repo = str(e[0]).strip()
                elif len(e) == 2:
                    name, repo = str(e[0]).strip(), str(e[1]).strip()
                else:
                    name, repo, branch = str(e[0]).strip(), str(e[1]).strip(), str(e[2]).strip()
            else:
                raise ValueError(f"插件项格式不支持: {e!r}（用 [名称,仓库] 或 [名称,仓库,分支] 或 URL）")
            if not name:
                tail = re.split(r"[/:]", repo.rstrip("/"))[-1]
                name = tail[:-4] if tail.endswith(".git") else tail
            if not name or name in (".", "..") or "/" in name or "\\" in name:
                raise ValueError(f"插件目录名不合法: {name!r}")
            if not repo.startswith(("http://", "https://", "git@")):
                raise ValueError(f"插件 {name} 的仓库地址不像 git URL: {repo!r}")
            if name.lower() in seen:
                raise ValueError(f"插件目录名重复: {name}")
            seen.add(name.lower())
            out.append([name, repo, branch])
        return out
    if k == "str_dict":
        v = raw
        if isinstance(raw, str):
            s = raw.strip()
            if not s:
                v = {}
            elif s.startswith("{"):
                v = json.loads(s)
            else:
                v = {}
                for seg in s.split(","):
                    if not seg.strip():
                        continue
                    a, sep, b = seg.partition("=")
                    if not sep:
                        raise ValueError("格式: 键=目录,键2=目录2 或 JSON 对象")
                    v[a.strip()] = b.strip()
        elif isinstance(v, list):
            try:
                v = {str(a): str(b) for a, b in v}
            except Exception:
                raise ValueError("列表形式每项需为 [键, 目录]")
        if not isinstance(v, dict):
            raise ValueError("需要 JSON 对象 {键: 子目录}")
        out = {}
        for a, b in v.items():
            a, b = str(a).strip(), str(b).strip().replace("\\", "/").strip("/")
            if not a or not b or ".." in b.split("/") or ":" in a or ":" in b:
                raise ValueError(f"非法目录映射: {a!r} -> {b!r}")
            out[a] = b
        return out
    if k == "assets":
        v = json.loads(raw) if isinstance(raw, str) and raw.strip().startswith("[") else raw
        if not isinstance(v, list):
            raise ValueError('ASSETS 需 JSON 数组，如 [["插件目录","相对路径","URL1","URL2"]]')
        out = []
        for e in v:
            if isinstance(e, dict):
                plugin = str(e.get("plugin") or "").strip()
                rel = str(e.get("path") or "").strip()
                urls = e.get("urls") or ([e["url"]] if e.get("url") else [])
            elif isinstance(e, (list, tuple)) and len(e) >= 3:
                plugin, rel, *rest = e
                plugin, rel, urls = str(plugin).strip(), str(rel).strip(), rest
            else:
                raise ValueError("ASSETS 每项需为 [插件目录, 相对路径, URL1, URL2...] 或对象")
            if not plugin or plugin in (".", "..") or "/" in plugin or "\\" in plugin:
                raise ValueError(f"ASSETS 插件目录名不合法: {plugin!r}")
            rel_norm = rel.replace("\\", "/").lstrip("/")
            if not rel_norm or ".." in rel_norm.split("/"):
                raise ValueError(f"ASSETS 插件内相对路径不合法: {rel!r}")
            urls = [str(u).strip() for u in urls if str(u).strip()]
            if not urls:
                raise ValueError(f"ASSETS {rel} 至少需要一个下载 URL")
            out.append([plugin, rel_norm, *urls])
        return out
    raise ValueError(f"未知类型: {k}")


def fmt_val(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return "" if v is None else str(v)


def apply_auto_defaults(cfg, src=None):
    base = Path(__file__).resolve().parent
    if not str(cfg.get("ROOT") or "").strip():
        cfg["ROOT"] = str(base)
        if src is not None:
            src["ROOT"] = "自动推导(脚本目录)"
    if not str(cfg.get("SHARED") or "").strip():
        cfg["SHARED"] = str(Path(cfg["ROOT"]) / "Shared")
        if src is not None:
            src["SHARED"] = "自动推导(<ROOT>/Shared)"
    if not cfg.get("BASE_PYTHON"):
        cfg["BASE_PYTHON"] = [sys.executable]
        if src is not None:
            src["BASE_PYTHON"] = "自动使用当前解释器"


def apply_config(cfg):
    global ROOT, SHARED, VENV_OVERRIDE, BASE_PYTHON, GPU_INDEX, MODELSCOPE_TIMEOUT, MS_CMD
    global MODELS, PLUGINS, ASSETS, YAML_MAP, MODEL_KINDS, GIT, COMFYUI_BRANCH, PLUGIN_BACKUPS, ISNETIS_URL
    global TORCH_VERSION, TORCHVISION_VERSION, TORCHAUDIO_VERSION
    global CUDA_TAGS, COMFYUI_REPO, COMFYUI_MANAGER_SPEC, ONNXRUNTIME_SPEC, ONNX_REQUIRE_GPU, OPENCV_VERSION
    global EXTRA_ARGS, AUTO_LOWVRAM, PIP_ALLOW_OFFICIAL, COMFY, NODES, MODELS_DIR, _MS_VER, _GPU
    ROOT = Path(cfg["ROOT"] or Path(__file__).resolve().parent)
    SHARED = Path(cfg["SHARED"] or (ROOT / "Shared"))
    VENV_OVERRIDE = cfg["VENV_PATH"]
    BASE_PYTHON = list(cfg["BASE_PYTHON"] or [sys.executable])
    GPU_INDEX = int(cfg["GPU_INDEX"])
    MODELSCOPE_TIMEOUT = int(cfg["MODELSCOPE_TIMEOUT"])
    MS_CMD = list(cfg["MODELSCOPE_CMD"] or ["modelscope"])
    MODELS = cfg["MODELS"]
    PLUGINS = [tuple(p) for p in cfg["PLUGINS"]]
    ASSETS = [list(a) for a in cfg["ASSETS"]]
    YAML_MAP = list(cfg["YAML_MAP"].items())
    MODEL_KINDS = sorted({v for _, v in YAML_MAP})
    GIT = list(cfg["GIT_CMD"] or ["git"])
    COMFYUI_BRANCH = cfg["COMFYUI_BRANCH"]
    PLUGIN_BACKUPS = cfg["PLUGIN_BACKUPS"]
    ISNETIS_URL = cfg["ISNETIS_URL"]
    TORCH_VERSION = cfg["TORCH_VERSION"]
    TORCHVISION_VERSION = cfg["TORCHVISION_VERSION"]
    TORCHAUDIO_VERSION = cfg["TORCHAUDIO_VERSION"]
    CUDA_TAGS = [(a, b) for a, b in cfg["CUDA_TAGS"]]
    COMFYUI_REPO = cfg["COMFYUI_REPO"]
    COMFYUI_MANAGER_SPEC = cfg["COMFYUI_MANAGER_SPEC"]
    ONNXRUNTIME_SPEC = cfg["ONNXRUNTIME_SPEC"]
    ONNX_REQUIRE_GPU = bool(cfg["ONNX_REQUIRE_GPU"])
    OPENCV_VERSION = cfg["OPENCV_VERSION"]
    EXTRA_ARGS = list(cfg["EXTRA_ARGS"])
    AUTO_LOWVRAM = bool(cfg["AUTO_LOWVRAM"])
    PIP_ALLOW_OFFICIAL = bool(cfg.get("PIP_ALLOW_OFFICIAL", True))
    COMFY = ROOT / "ComfyUI"
    NODES = COMFY / "custom_nodes"
    MODELS_DIR = SHARED / "models"
    _MS_VER = None
    _GPU = None


def show_table(cfg, src):
    say("配置项（来源: 默认兜底 / 预设模板 / config.json / --config / --set / 自动推导 / 用户输入）")
    for k in DEFAULTS:
        req = "必填" if k in REQUIRED else "可选"
        print(f"  {k:22s} [{req}] = {fmt_val(cfg[k]) or '<空>'}    <{src[k]}>")


def validate_required(cfg):
    apply_auto_defaults(cfg)
    missing = [k for k in REQUIRED if is_missing(cfg[k])]
    if missing:
        print("缺失必填项: " + ", ".join(missing), file=sys.stderr)
        print("请运行 python comfyui_cn_setup.py config 交互填写，或用 --set 键=值 / --config 文件提供", file=sys.stderr)
        raise SystemExit(1)


def configure(cfg, src, interactive, save_path, save=True):
    apply_auto_defaults(cfg, src)
    show_table(cfg, src)
    if interactive:
        print("逐项确认：直接回车保留当前值；输入 clear 清空/恢复自动（仅可选或自动项）；可先用 --preset xueshi 载入示例再改")
        for k in DEFAULTS:
            if k in HINTS:
                print("  " + HINTS[k])
            while True:
                try:
                    raw = input(f"{k} 当前={fmt_val(cfg[k]) or '<空>'} 【{src[k]}】 新值(回车保留): ").strip()
                except KeyboardInterrupt:
                    print("\n已取消配置，未保存")
                    raise SystemExit(130)
                except EOFError:
                    raw = ""
                if raw == "":
                    break
                if raw == "clear":
                    if k in REQUIRED and k not in ("ROOT", "SHARED", "BASE_PYTHON"):
                        print("  必填项不能清空，已保留原值")
                        break
                    if KINDS[k] in ("argv", "cuda_tags", "models", "plugins", "assets"):
                        cfg[k] = []
                    elif KINDS[k] in ("backups", "str_dict"):
                        cfg[k] = {}
                    elif KINDS[k] in ("path", "path_opt", "str", "str_opt"):
                        cfg[k] = ""
                    else:
                        print("  该项不支持 clear，已保留原值")
                        break
                    apply_auto_defaults(cfg, src)
                    src[k] = "用户输入(clear)"
                    break
                try:
                    cfg[k] = parse_value(k, raw)
                    src[k] = "用户输入"
                    if k == "ROOT" and src.get("SHARED", "").startswith("自动推导"):
                        cfg["SHARED"] = str(Path(cfg["ROOT"]) / "Shared")
                        src["SHARED"] = "自动推导(<ROOT>/Shared)"
                    break
                except Exception as e:
                    print("  输入无效:", e)
    validate_required(cfg)
    if not save:
        say("按 --no-save 未写入配置文件，仅本次运行生效")
        return
    try:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"保存配置失败 {save_path}: {e}")
    say("配置已保存:", save_path)


def overlay_file(cfg, src, path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"读取配置失败 {path}: {e}")
    if not isinstance(data, dict):
        raise SystemExit(f"配置文件必须是 JSON 对象: {path}")
    for k, v in data.items():
        if k not in DEFAULTS:
            say(f"忽略配置文件中的未知项 {k!r}（{path.name}）")
            continue
        try:
            cfg[k] = parse_value(k, v)
        except Exception as e:
            raise SystemExit(f"配置项 {k} 无效: {e}")
        src[k] = f"配置文件({path.name})"


def venv_py_in(d):
    for rel in (("Scripts", "python.exe"), ("bin", "python"), ("bin", "python3")):
        p = d.joinpath(*rel)
        if p.is_file():
            return p
    return None


def find_venv():
    if VENV_OVERRIDE:
        d = Path(VENV_OVERRIDE)
        return d, venv_py_in(d)
    cands = [ROOT / "venv"]
    p = ROOT.resolve().parent
    while True:
        cands.append(p / "venv")
        if p.parent == p:
            break
        p = p.parent
    if ROOT.exists():  # 兜底只扫 ROOT 的直接子目录，不递归
        try:
            for child in sorted(ROOT.iterdir()):
                if child.is_dir():
                    cands.append(child / "venv")
        except OSError:
            pass
    seen = set()
    for d in cands:
        key = str(d).lower() if os.name == "nt" else str(d)
        if key in seen:
            continue
        seen.add(key)
        py = venv_py_in(d)
        if py:
            return d, py
    return None, None


def resolve_venv():
    global VENV, VENV_PY
    d, py = find_venv()
    if d and py:
        VENV, VENV_PY = d, py
        return True
    VENV = Path(VENV_OVERRIDE) if VENV_OVERRIDE else ROOT / "venv"
    VENV_PY = (VENV / "Scripts" / "python.exe") if os.name == "nt" else (VENV / "bin" / "python")
    return False


def detect_gpu(show=False):
    global _GPU
    if _GPU is None:
        try:
            r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        except FileNotFoundError:
            raise SystemExit("找不到 nvidia-smi：先装 NVIDIA 驱动")
        if show:
            print(r.stdout)
        m = re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", r.stdout)
        if r.returncode != 0 or not m:
            raise SystemExit("nvidia-smi 运行异常，读不到驱动 CUDA 版本")
        driver_cuda = tuple(int(x) for x in m.group(1).split(".")[:2])
        picks = [(tuple(int(x) for x in v.split(".")), tag) for v, tag in CUDA_TAGS if tuple(int(x) for x in v.split(".")) <= driver_cuda]
        if not picks:
            raise SystemExit(f"驱动 CUDA {m.group(1)} 低于 CUDA_TAGS 最低项，请升级驱动或补充 CUDA_TAGS")
        gpus = []
        r2 = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        for ln in (r2.stdout or "").splitlines():
            parts = [x.strip() for x in ln.split(",")]
            try:
                gpus.append((int(parts[0]), ", ".join(parts[1:-1]), int(float(parts[-1]))))
            except (ValueError, IndexError):
                pass
        if not gpus:
            v = re.search(r"\d+MiB\s*/\s*(\d+)MiB", r.stdout)
            gpus = [(0, "GPU0", int(v.group(1)) if v else 0)]
        g = next((x for x in gpus if x[0] == GPU_INDEX), None) or max(gpus, key=lambda x: x[2])
        _GPU = (max(picks)[1], g[2], m.group(1), g[0], g[1])
    return _GPU


def min_size(path):
    return {".gguf": 1 << 20, ".safetensors": 1 << 10, ".onnx": 1 << 20}.get(Path(path).suffix.lower(), 16)


def valid_file(path, min_bytes=1024, sha256=""):
    try:
        if not path.exists() or path.stat().st_size < min_bytes:
            return False
        with open(path, "rb") as f:
            head = f.read(64)
        ext = path.suffix.lower()
        if ext not in (".safetensors", ".json", ".yaml", ".yml", ".txt", ".md") and head.lstrip()[:1] in (b"<", b"{", b"["):
            return False
        if ext == ".onnx" and sum(32 <= b < 127 for b in head[:32]) >= 28:
            return False
        if ext == ".gguf" and head[:4] != b"GGUF":
            return False
        if ext == ".safetensors":
            hlen = int.from_bytes(head[:8], "little")
            if not (1 < hlen < 100_000_000 and head[8:9] == b"{" and path.stat().st_size >= hlen + 8):
                return False
        if sha256:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest().lower() == sha256.lower()
        return True
    except OSError:
        return False


def fetch(url, dest, tries=3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    need = min_size(dest)
    for i in range(tries):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                if "text/html" in (resp.headers.get("Content-Type") or "").lower():
                    tmp.unlink(missing_ok=True)
                    raise ValueError("返回 HTML 页面，疑似错误页")
                mode = "ab" if have and getattr(resp, "status", 0) == 206 else "wb"
                cl = resp.headers.get("Content-Length")
                want_total = (have if mode == "ab" else 0) + int(cl) if (cl and cl.isdigit()) else None
                first = resp.read(1 << 16)
                if not first and (want_total is None or want_total > have):
                    raise OSError("服务器未返回数据，保留原断点")
                with open(tmp, mode) as f:
                    f.write(first)
                    shutil.copyfileobj(resp, f, 1 << 20)
            if want_total is not None and tmp.stat().st_size != want_total:
                warn(f"下载未完整 ({tmp.stat().st_size}/{want_total})，保留断点下次续传:", dest.name)
            elif valid_file(tmp, need):
                tmp.replace(dest)
                ok("下载完成:", dest.name)
                return True
            else:
                warn("文件校验未通过（大小/文件头不对），丢弃重下:", dest.name)
                tmp.unlink(missing_ok=True)
        except ValueError as e:
            warn("下载被拒绝:", e)
            tmp.unlink(missing_ok=True)
        except Exception as e:
            warn("下载中断（保留断点续传）:", e)
        if i + 1 < tries:
            time.sleep(2)
    return False


def backups_for(name):
    v = PLUGIN_BACKUPS.get(name, [])
    if isinstance(v, str):
        v = [v]
    return [u for u in v if u]


def venv_env(extra=None):
    # 不带入外部 PYTHONPATH，避免 venv 的 Python 加载宿主（或 Agent 沙箱）的 sitecustomize
    env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    env["PYTHONIOENCODING"] = "utf-8"
    if extra:
        env.update(extra)
    return env


def constraints_file():
    r = subprocess.run([str(VENV_PY), "-c", TORCH_META_CODE], capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())
    installed = dict(ln.split("=", 1) for ln in r.stdout.splitlines() if "=" in ln)
    pins = []
    for p, v in (("torch", TORCH_VERSION), ("torchvision", TORCHVISION_VERSION), ("torchaudio", TORCHAUDIO_VERSION)):
        ver = installed.get(p, "").strip()
        if ver:
            pins.append(f"{p}=={ver}")
        elif v and v.strip().lower() not in ("off", "none", "skip", "auto"):
            pins.append(f"{p}=={v.strip()}")
    if not pins:
        return None
    ROOT.mkdir(parents=True, exist_ok=True)
    f = ROOT / "constraints.txt"
    f.write_text("\n".join(pins) + "\n", encoding="utf-8")
    say("torch 锁定:", ", ".join(pins))
    return f


def site_dirs():
    out = [VENV / "Lib" / "site-packages"]
    out += list(VENV.glob("lib/python*/site-packages"))
    return [p for p in out if p.exists()]


def clean_site_residue():
    for sp in site_dirs():
        for p in sp.glob("~*"):
            try:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
            except OSError:
                pass


def pip_uninstall(pkgs):
    subprocess.run([str(VENV_PY), "-m", "pip", "uninstall", "-y", "--disable-pip-version-check", *pkgs],
                   capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())


def _is_official_url(url):
    return url.rstrip("/").lower() == OFFICIAL_PYPI


def pip_mirror_list(mirrors, allow_official=None):
    seq = list(mirrors)
    is_pypi_group = mirrors is PIP_MIRRORS or (bool(seq) and seq[0] == PIP_MIRRORS[0])
    use_official = is_pypi_group if allow_official is None else bool(allow_official)
    if use_official and PIP_ALLOW_OFFICIAL and not any(_is_official_url(u) for u in seq):
        seq.append(OFFICIAL_PYPI)
    return seq


def last_missing_pkg(out):
    # pip 可能先列一堆 Ignored 版本，真正失败对象看最后一条 No matching distribution
    text = out or ""
    hits = re.findall(r"No matching distribution found for\s+([^\s,]+)", text, re.I)
    if hits:
        return hits[-1]
    legacy = re.findall(r"Could not find a version that satisfies the requirement\s+([^\s,]+)", text, re.I)
    return legacy[-1] if legacy else ""


def pip_install(args, mirrors, extra_env=None, constraint=None, allow_official=None):
    seq = pip_mirror_list(mirrors, allow_official)
    last_out, conflict_seen, missing_seen = "", False, False
    for idx, raw in enumerate(seq):
        url = raw.format(cu=detect_gpu()[0]) if "{cu}" in raw else raw
        official = _is_official_url(url)
        clean_site_residue()
        timeout, retries = ("120", "5") if official else ("60", "3")
        cmd = [str(VENV_PY), "-m", "pip", "install", "--disable-pip-version-check",
               "--timeout", timeout, "--retries", retries, *args, "-i", url]
        if constraint:
            cmd += ["-c", str(constraint)]  # 用参数传路径，避免 PIP_CONSTRAINT 按空格拆路径
        say("pip（官方 PyPI 兜底）:" if official else "pip:", ctext(url, "magenta" if official else "cyan"))
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env(extra_env))
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode == 0:
            if official:
                ok(f"已通过官方 PyPI 兜底安装成功: {' '.join(args)}")
            else:
                ok(f"pip 安装成功（镜像 {idx + 1}/{len(seq)}）: {' '.join(args)[:100]}")
            return
        last_out = out
        print(ctext("\n".join(out.strip().splitlines()[-6:]), "gray"), flush=True)
        if re.search(r"WinError 5|拒绝访问|Access is denied", out):
            raise SystemExit(ctext("pip 被文件占用：关掉所有 python / ComfyUI 进程，用管理员终端重跑", "red", bold=True))

        missing = last_missing_pkg(out)
        conflict = bool(re.search(r"ResolutionImpossible|conflicting dependencies|cannot install .* because|are incompatible", out, re.I))
        conflict_seen = conflict_seen or conflict
        missing_seen = missing_seen or bool(missing)
        official_later = any(_is_official_url(u) for u in seq[idx + 1:])

        if missing:
            name = re.split(r"[=<>!~\[(]", missing)[0]
            if official:
                err(f"官方 PyPI 也找不到匹配版本: {missing}")
                if re.search(r"require a different python version", out, re.I):
                    warn(f"{name} 有发行版但不支持当前 Python 版本（上方 Ignored 列表说明版本受限，并非镜像缺包）")
            else:
                tail_hint = "全失败后回退官方" if official_later else "全失败后报错（未启用官方 PyPI 兜底）"
                warn(f"可能是镜像缺包，正在换源；{tail_hint}（缺包: {name}）")
        elif conflict:
            warn("当前镜像依赖解析冲突，换下一个镜像重试")
        else:
            warn("当前镜像连接/下载失败，换下一个镜像重试")

    notes = []
    if conflict_seen:
        notes.append("出现过依赖解析冲突（可能是插件要求与锁定的 torch 冲突，非单纯缺包）")
    if missing_seen:
        notes.append("官方 PyPI 兜底也未能找到匹配发行版，请核对包名/版本约束及 Python 版本要求"
                     if any(_is_official_url(u) for u in seq)
                     else "国内镜像提示缺包，且未回退官方 PyPI（可设 PIP_ALLOW_OFFICIAL=true 开启官方兜底）")
    hint = ("；" + "；".join(notes)) if notes else ""
    tail = "\n最后输出:\n" + "\n".join(last_out.strip().splitlines()[-15:])
    raise SystemExit(ctext(f"pip 失败（所有源都试过）: {' '.join(args)}{hint}", "red", bold=True) + ctext(tail, "gray"))


def unique_sibling(dest, tag):
    base = dest.with_name(f"{dest.name}_{tag}")
    if not base.exists():
        return base
    i = 1
    while dest.with_name(f"{dest.name}_{tag}.{i}").exists():
        i += 1
    return dest.with_name(f"{dest.name}_{tag}.{i}")


def rm_tree(path):
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        try:
            path.rename(unique_sibling(path, "del"))
        except OSError:
            pass


def repo_complete(dest, plugin=True):
    if not dest.is_dir():
        return False
    try:
        if plugin:
            return (dest / "__init__.py").is_file() or any(dest.glob("*.py"))
        return (dest / "main.py").is_file() and (dest / "requirements.txt").is_file()
    except OSError:
        return False


def clone_repo(url, dest, backups=(), branch="", plugin=True):
    if repo_complete(dest, plugin):
        say("已存在，跳过:", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    stale = None
    if dest.exists():
        stale = unique_sibling(dest, "stale")
        try:
            dest.rename(stale)
        except OSError as e:
            raise SystemExit(f"目录不完整但无法移走 {dest}（文件可能被占用，请关闭 python/编辑器）: {e}")
        say("目录不完整，已移到", stale.name)
    for old in dest.parent.glob(dest.name + "_tmp*"):
        rm_tree(old)
    tmp = unique_sibling(dest, "tmp")
    srcs = list(backups) + [p + url for p in GH_PREFIXES] + [url]
    if "github.com/" in url:
        srcs.append("https://gitclone.com/" + url.split("://", 1)[1])
    for src in srcs:
        rm_tree(tmp)
        say("git clone:", src)
        cmd = [*(GIT or ["git"]), "-c", "core.longpaths=true", "-c", "http.version=HTTP/1.1",
               "-c", "http.lowSpeedLimit=1024", "-c", "http.lowSpeedTime=30",
               "clone", "--depth", "1", *(["-b", branch] if branch else []), src, str(tmp)]
        env = venv_env({"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "echo"})
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=360)
        except FileNotFoundError:
            raise SystemExit(f"找不到 git（当前 GIT_CMD={' '.join(GIT) if GIT else 'git'}）：安装 Git 并加入 PATH，或在配置里改 GIT_CMD 为 git.exe 完整路径")
        except subprocess.TimeoutExpired:
            warn("克隆失败: 超时（6 分钟），换下一个源")
            continue
        if r.returncode == 0 and repo_complete(tmp, plugin):
            try:
                tmp.replace(dest)
            except OSError as e:
                raise SystemExit(ctext(f"克隆完成但无法写入 {dest}: {e}", "red", bold=True))
            if stale and (stale / "ckpts").is_dir() and not (dest / "ckpts").exists():
                shutil.move(str(stale / "ckpts"), str(dest / "ckpts"))
                say("已带回原 ckpts 目录:", dest.name)
            if stale:
                rm_tree(stale)
            ok("克隆成功:", dest.name)
            return
        if r.returncode == 0:
            warn("克隆失败: 克隆后目录缺少关键文件（如 main.py / requirements.txt）")
        else:
            warn("克隆失败:", ((r.stderr or r.stdout or "").strip().splitlines() or ["未知错误"])[-1])
    rm_tree(tmp)
    raise SystemExit(ctext(f"克隆失败: {url}（在 PLUGIN_BACKUPS 填 gitcode/gitee 备份后重试）", "red", bold=True))


def pick_download(tmp, remote):
    rp = Path(remote)
    direct = tmp / rp
    if direct.is_file():
        return direct
    matches = [p for p in tmp.rglob(rp.name) if p.is_file() and p.stat().st_size > 0]
    matches.sort(key=lambda p: (not p.as_posix().endswith(rp.as_posix()), len(p.parts)))
    return matches[0] if matches else None


def ms_cli_info():
    global _MS_VER
    if _MS_VER is None:
        try:
            r = subprocess.run([*MS_CMD, "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, env=venv_env())
            m = re.search(r"ModelScope CLI\s*([\d.]+)|(\d+\.\d+\.\d+)", (r.stdout or "") + (r.stderr or "")) if r.returncode == 0 else None
            _MS_VER = next((g for g in m.groups() if g), "") if m else ("ok" if r.returncode == 0 else "")
        except (OSError, subprocess.TimeoutExpired):
            _MS_VER = ""
        if _MS_VER:
            say("ModelScope CLI:", _MS_VER)
    return _MS_VER


def step_gpu():
    cu, vram, drv, gidx, gname = detect_gpu(show=True)
    say(f"GPU{gidx} {gname} 显存 {vram} MiB；驱动 CUDA {drv} -> 选 {cu}")
    if AUTO_LOWVRAM and 0 < vram <= 8192:
        say("显存 <= 8G：启动自动加 --lowvram --cuda-malloc（关浏览器/壁纸；AUTO_LOWVRAM=False 可关闭）")


def step_venv():
    created = False
    if not VENV_PY.exists():
        say("未找到可用 venv，创建:", VENV)
        VENV.parent.mkdir(parents=True, exist_ok=True)
        candidates = []
        for cand in (BASE_PYTHON, [sys.executable], ["python"]):
            cl = list(cand) if cand else [sys.executable]
            if cl not in candidates:
                candidates.append(cl)
        r = None
        for cmd in candidates:
            try:
                say("创建 venv:", " ".join(cmd))
                r = subprocess.run(cmd + ["-m", "venv", str(VENV)], capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())
                break
            except FileNotFoundError:
                say(f"找不到 {cmd[0]}，回退尝试下一个解释器")
        if r is None:
            raise SystemExit("找不到可用 Python 建 venv（已回退尝试当前解释器/python）：请用 config 或 --set BASE_PYTHON 指定解释器路径")
        if r.returncode != 0 or not VENV_PY.exists():
            raise SystemExit("创建 venv 失败: " + (r.stderr or r.stdout or "")[-500:])
        created = True
        if not resolve_venv() or not VENV_PY.exists():
            raise SystemExit("venv 创建后仍未找到解释器（Scripts/python.exe 或 bin/python）")
    say("使用 venv:", VENV, "->", VENV_PY)
    r = subprocess.run([str(VENV_PY), "-c", "import sys;print('%d.%d.%d' % sys.version_info[:3])"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())
    verstr = r.stdout.strip()
    say("venv Python:", verstr or (r.stderr or "").strip())
    try:
        ver = tuple(int(x) for x in verstr.split(".")[:2])
    except ValueError:
        raise SystemExit("读不到 venv Python 版本，删掉 venv 目录后重跑")
    if not (PY_MIN <= ver < PY_MAX):
        if VENV.resolve() == (ROOT / "venv").resolve():
            hint = "删掉 ROOT/venv 后重建即可"
        else:
            hint = f"这是探测到的非 ROOT/venv 环境，不要误删；请用 config/--set 设置 VENV_PATH 指向专用目录，或调整 BASE_PYTHON 后重建"
        raise SystemExit(f"venv Python {verstr} 不在 {PY_MIN} ~ {PY_MAX}（不含）范围内；{hint}")
    if created:
        pip_install(["--upgrade", "pip"], PIP_MIRRORS)


def step_comfy():
    clone_repo(COMFYUI_REPO, COMFY, backups=backups_for("ComfyUI"), branch=COMFYUI_BRANCH, plugin=False)


def step_torch():
    detect_gpu()
    specs = [f"torch=={TORCH_VERSION}" if TORCH_VERSION else "torch"]
    for p, v in (("torchvision", TORCHVISION_VERSION), ("torchaudio", TORCHAUDIO_VERSION)):
        v = (v or "").strip()
        if v.lower() in ("off", "none", "skip"):
            warn(f"{p} 设为不装；注意 ComfyUI 的 requirements 若包含它，deps 阶段仍可能装到 PyPI 版本")
            continue
        specs.append(f"{p}=={v}" if v and v.lower() != "auto" else p)
    pip_install(["--upgrade", "--no-deps", *specs], TORCH_MIRRORS)
    d = subprocess.run([str(VENV_PY), "-c", TORCH_DEP_CODE], capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())
    deps = list(dict.fromkeys(ln.strip() for ln in d.stdout.splitlines() if ln.strip()))
    if deps:
        dep_file = ROOT / "_torch_deps.txt"
        dep_file.write_text("\n".join(deps) + "\n", encoding="utf-8")
        try:
            pip_install(["-r", str(dep_file)], PIP_MIRRORS, constraint=constraints_file())
        finally:
            dep_file.unlink(missing_ok=True)
    r = subprocess.run([str(VENV_PY), "-c", "import torch;print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())
    print(r.stdout.strip() or r.stderr.strip())
    if "True" not in r.stdout:
        raise SystemExit(ctext("torch 未启用 CUDA：核对驱动 CUDA / CUDA_TAGS / TORCH_VERSION 后重跑 torch 步骤", "red", bold=True))


def ensure_onnxruntime(env):
    if not ONNXRUNTIME_SPEC:
        return
    if ONNXRUNTIME_SPEC.startswith("onnxruntime-gpu"):
        pip_uninstall(["onnxruntime", "onnxruntime-gpu"])
    pip_install([ONNXRUNTIME_SPEC], PIP_MIRRORS, constraint=env)
    r = subprocess.run([str(VENV_PY), "-c", "import onnxruntime as o;print(o.get_available_providers())"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())
    print("onnxruntime:", r.stdout.strip() or r.stderr.strip(), flush=True)
    if "CUDAExecutionProvider" not in r.stdout:
        msg = "onnxruntime 未启用 CUDA，DWPose 会退回 CPU"
        if ONNX_REQUIRE_GPU:
            raise SystemExit(msg + "；核对 ONNXRUNTIME_SPEC 与 CUDA 版本，或用 config / --set 设 ONNX_REQUIRE_GPU=false")
        warn(msg)


def step_deps():
    req = COMFY / "requirements.txt"
    if not req.exists():
        raise SystemExit("缺少 ComfyUI/requirements.txt，先跑 comfy 步骤")
    env = constraints_file()
    pip_install(["-r", str(req)], PIP_MIRRORS, constraint=env)
    if COMFYUI_MANAGER_SPEC:
        pip_install(["--upgrade", COMFYUI_MANAGER_SPEC], PIP_MIRRORS, constraint=env)
    ensure_onnxruntime(env)


def step_nodes():
    NODES.mkdir(parents=True, exist_ok=True)
    env = constraints_file()
    for name, repo, branch in PLUGINS:
        dest = NODES / name
        clone_repo(repo, dest, backups=backups_for(name), branch=branch, plugin=True)
        req = dest / "requirements.txt"
        if req.exists():
            pip_install(["-r", str(req)], PIP_MIRRORS, constraint=env)
    if OPENCV_VERSION:
        pip_uninstall(["opencv-python", "opencv-contrib-python", "opencv-python-headless"])
        clean_site_residue()
        pip_install([f"opencv-python=={OPENCV_VERSION}", f"opencv-contrib-python=={OPENCV_VERSION}"], PIP_MIRRORS, constraint=env)
        cv_check = "import importlib.metadata as m,cv2;print(m.version('opencv-contrib-python'), hasattr(cv2,'ximgproc') and hasattr(cv2.ximgproc,'guidedFilter'))"
        r = subprocess.run([str(VENV_PY), "-c", cv_check], capture_output=True, text=True, encoding="utf-8", errors="replace", env=venv_env())
        print("opencv:", r.stdout.strip() or r.stderr.strip(), flush=True)
        if r.returncode != 0 or f"{OPENCV_VERSION} True" not in r.stdout.strip().splitlines()[-1:]:
            raise SystemExit("OpenCV 固定版本未生效或缺 ximgproc.guidedFilter：关闭 python 进程后重跑 nodes，或检查镜像里是否有该版本")
    ensure_onnxruntime(env)


def expand_asset_urls(url_templates):
    out = []
    for u in url_templates:
        cands = [u.replace("{hf}", b) for b in HF_MIRRORS] if "{hf}" in u else [u]
        if "hf-mirror.com" in u:
            cands.append(u.replace("hf-mirror.com", "huggingface.co"))
        elif "huggingface.co" in u:
            cands.append(u.replace("huggingface.co", "hf-mirror.com"))
        for c in cands:
            if c not in out:
                out.append(c)
    return out


def fetch_asset(dest, url_templates):
    if valid_file(dest, min_size(dest)):
        say("已有，跳过:", dest.name)
        return True
    for u in expand_asset_urls(url_templates):
        if fetch(u, dest):
            say("已下载:", dest.name)
            return True
    return False


def step_assets():
    if not ASSETS and not (ISNETIS_URL or "").strip():
        say("ASSETS 与 ISNETIS_URL 均为空：跳过额外插件资源下载")
        return
    for plugin, rel, *urls in ASSETS:
        pdir = NODES / plugin
        if not pdir.is_dir():
            say(f"未安装插件 {plugin}（目录不存在），跳过资源: {rel}")
            continue
        if not fetch_asset(pdir / rel, urls):
            raise SystemExit(f"插件资源下载失败: {plugin}/{rel}（检查 ASSETS 中的 URL，或在 config 里删除该项跳过）")
    url = (ISNETIS_URL or "").strip()
    if url:
        udir = NODES / "ComfyUI-Unblend"
        if not udir.is_dir():
            say("ComfyUI-Unblend 目录不存在，跳过 isnetis.onnx")
        elif not fetch_asset(udir / "models" / "isnetis.onnx", [url]):
            raise SystemExit("isnetis.onnx 下载失败：检查 ISNETIS_URL，或在 config 里 clear 跳过")


def step_models():
    if not MODELS:
        say("MODELS 为空：在 config 里填写或跳过")
        return
    tmp = ROOT / "_dl_tmp"
    for entry in MODELS:
        repo, remote, kind, name = entry[:4]
        hf = entry[4] if len(entry) > 4 else ""
        digest = entry[5] if len(entry) > 5 else ""
        if kind not in MODEL_KINDS:
            raise SystemExit(f"MODELS 的 kind={kind!r} 不合法，可选: {MODEL_KINDS}")
        dest = MODELS_DIR / kind / (name or Path(remote).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        need = min_size(dest)
        if valid_file(dest, need, digest):
            say("已有，跳过:", dest.name)
            continue
        dest.unlink(missing_ok=True)
        rm_tree(tmp)
        ok = False
        if ms_cli_info():
            try:
                r = subprocess.run([*MS_CMD, "download", "--model", repo, remote, "--local_dir", str(tmp)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=MODELSCOPE_TIMEOUT or None, env=venv_env())
                out = (r.stdout or "") + (r.stderr or "")
                if r.returncode == 0:
                    f = pick_download(tmp, remote)
                    if f:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(f), str(dest))
                        ok = True
                elif re.search(r"unrecognized arguments|no such option|invalid choice|usage:", out, re.I):
                    say("当前 ModelScope CLI 不支持该参数格式，请升级 modelscope")
                else:
                    say("ModelScope 下载失败（仓库/路径/网络）:", repo, remote)
            except subprocess.TimeoutExpired:
                say("ModelScope 超时（调大 MODELSCOPE_TIMEOUT）:", repo, remote)
        if ok and not valid_file(dest, need, digest):
            say("校验未通过，丢弃:", dest.name)
            dest.unlink(missing_ok=True)
            ok = False
        if not ok and hf:
            say("改用 HF 回退:", hf)
            if hf.startswith("http"):
                ok = fetch(hf, dest)
            else:
                ok = any(fetch(f"{base}/{hf}/resolve/main/{remote}", dest) for base in HF_MIRRORS)
            if ok and not valid_file(dest, need, digest):
                say("文件头/大小/哈希校验未通过:", dest.name)
                dest.unlink(missing_ok=True)
                ok = False
        rm_tree(tmp)  # 连同嵌套目录、.___temp、.msc 一起清掉
        if not ok:
            raise SystemExit(f"模型下载失败: {repo} / {remote}（在 config 的 MODELS 第5项填对应 HF 仓库或完整 URL）")
        say("已拍平到位:", dest)


def launch_cmd(allow_no_gpu=False):
    args = list(EXTRA_ARGS)
    try:
        vram = detect_gpu()[1]
    except SystemExit as e:
        if not allow_no_gpu:
            raise
        say("GPU 检测失败（%s），按不带低显存参数生成 bat" % e)
        vram = 0
    if AUTO_LOWVRAM and 0 < vram <= 8192:
        args = [a for a in ("--lowvram", "--cuda-malloc") if a not in args] + args
    return [str(VENV_PY), "main.py", *args, "--extra-model-paths-config", str(COMFY / "extra_model_paths.yaml"), "--input-directory", str(SHARED / "input"), "--output-directory", str(SHARED / "output")]


def step_config():
    if not COMFY.exists():
        say("ComfyUI 尚未安装，跳过目录/yaml/bat 生成")
        return
    for k in MODEL_KINDS:
        (MODELS_DIR / k).mkdir(parents=True, exist_ok=True)
    for k in ("input", "output"):
        (SHARED / k).mkdir(parents=True, exist_ok=True)
    yaml = COMFY / "extra_model_paths.yaml"
    if yaml.exists():
        say("已存在，保留手改内容:", yaml.name, "（删掉它重跑即可重建）")
    else:
        lines = ["comfyui:", f"    base_path: {json.dumps(SHARED.as_posix(), ensure_ascii=False)}", "    is_default: true"] + [f"    {k}: models/{v}" for k, v in YAML_MAP]
        yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    parts = []
    for c in launch_cmd(allow_no_gpu=True):
        c = c.replace("%", "%%")
        parts.append(f'"{c}"' if re.search(r'\s|[&^<>|"]', c) else c)
    bat = ROOT / "run_comfyui.bat"
    bat.write_text("@echo off\nchcp 65001 >nul\nset \"HF_ENDPOINT=" + HF_MIRRORS[0] + "\"\ncd /d \"" + str(COMFY) + "\"\n" + " ".join(parts) + "\npause\n", encoding="utf-8")
    say("配置就绪:", yaml.name, "/", bat.name)


def step_launch():
    if not (COMFY / "main.py").exists():
        raise SystemExit("还没装好 ComfyUI，先跑 all")
    if not (COMFY / "extra_model_paths.yaml").exists():
        step_config()
    stuck = COMFY / "user" / "__manager" / "install-scripts.txt"
    if stuck.exists():
        i = 1
        while stuck.with_name(f"install-scripts.txt.bak.{i}").exists():
            i += 1
        bak = stuck.with_name(f"install-scripts.txt.bak.{i}")
        shutil.move(str(stuck), str(bak))
        say("Manager 残留脚本已备份为", bak.name)
    cmd = launch_cmd()
    print("启动:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(COMFY), env=venv_env({"HF_ENDPOINT": HF_MIRRORS[0]}))


STEPS = {
    "gpu": step_gpu,
    "venv": step_venv,
    "comfy": step_comfy,
    "torch": step_torch,
    "deps": step_deps,
    "nodes": step_nodes,
    "assets": step_assets,
    "models": step_models,
    "config": step_config,
    "launch": step_launch,
}


NEED_VENV = {"torch", "deps", "nodes", "assets", "launch"}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="ComfyUI 环境搭建脚本（纯标准库）：python comfyui_cn_setup.py [all|步骤...]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "常用方式:\n"
            "  python comfyui_cn_setup.py config                         交互向导填写并保存 config.json\n"
            "  python comfyui_cn_setup.py all                           按 config.json 跑全流程（首次自动进向导）\n"
            "  python comfyui_cn_setup.py config --preset xueshi         向导中载入血泪史9插件+DWPose/isnetis示例再逐项改\n"
            "  python comfyui_cn_setup.py config --preset xueshi --no-input  直接把示例预设合并保存进 config.json\n"
            "  python comfyui_cn_setup.py all --config my.json          独立使用指定配置文件\n"
            "  python comfyui_cn_setup.py all --no-input --set ROOT=D:/ComfyUI --set PLUGINS=[]\n"
        ),
    )
    ap.add_argument("steps", nargs="*", default=["all"], help="all 或 " + "/".join(STEPS))
    ap.add_argument("--config", help="指定配置文件路径（默认读脚本同目录 config.json；不存在则创建）")
    ap.add_argument("--preset", choices=list(PRESETS), help="先载入内置示例预设（xueshi=血泪史9插件+DWPose/isnetis模板），可被 config.json 和 --set 再覆盖")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="覆盖单项配置，可重复")
    ap.add_argument("--no-input", action="store_true", help="禁止交互提问，非交互/自动化为默认行为")
    ap.add_argument("--no-save", action="store_true", help="配置向导只看/只本次生效，不写入配置文件")
    args = ap.parse_args(argv)
    raw_steps = args.steps or ["all"]
    steps = ([k for k in STEPS if k != "launch" and k not in raw_steps] + [s for s in raw_steps if s != "all"]) if "all" in raw_steps else raw_steps
    for s in steps:
        if s not in STEPS:
            raise SystemExit(f"未知步骤: {s}；可选: all, {', '.join(STEPS)}")
    cfg = json.loads(json.dumps(DEFAULTS))
    src = {k: "默认兜底" for k in DEFAULTS}
    if args.preset:
        preset = json.loads(json.dumps(PRESETS[args.preset]))
        for k, v in preset.items():
            cfg[k], src[k] = parse_value(k, v), f"预设模板({args.preset})"
    default_file = Path(__file__).resolve().parent / CONFIG_NAME
    configured = default_file.exists()
    if default_file.exists() and not args.config:
        overlay_file(cfg, src, default_file)
    save_path = default_file
    if args.config:
        cf = Path(args.config)
        save_path = cf
        configured = cf.exists()
        if cf.exists():
            overlay_file(cfg, src, cf)
    set_keys = []
    for item in args.set:
        key, sep, val = item.partition("=")
        key = key.strip()
        if not sep or key not in DEFAULTS:
            raise SystemExit(f"--set 格式错误或未知项: {item}（格式 KEY=VALUE，可选键见 config.json）")
        try:
            cfg[key] = parse_value(key, val)
        except Exception as e:
            raise SystemExit(f"--set {key} 无效: {e}")
        src[key] = "命令行(--set)"
        set_keys.append(key)
    apply_auto_defaults(cfg, src)
    wizard = ("config" in raw_steps) or ("all" in raw_steps and not configured)
    if wizard:
        interactive = sys.stdin.isatty() and not args.no_input
        save_ok = not args.no_save and (interactive or bool(args.config) or "config" in raw_steps)
        configure(cfg, src, interactive, save_path, save=save_ok)
    else:
        validate_required(cfg)
        if set_keys:
            say("命令行覆盖:", ", ".join(f"{k}={fmt_val(cfg[k])}" for k in set_keys))
    apply_config(cfg)
    if resolve_venv():
        say("探测到 venv:", VENV, "->", VENV_PY)
    else:
        say("未找到可用 venv，将创建:", VENV)
    first_need = next((i for i, s in enumerate(steps) if s in NEED_VENV), None)
    venv_idx = steps.index("venv") if "venv" in steps else None
    if first_need is not None and (venv_idx is None or first_need < venv_idx):
        if not VENV_PY.exists():
            say("当前步骤需要 venv，先自动执行 venv 步骤")
            step_venv()
        if not VENV_PY.exists():
            raise SystemExit(f"venv 不可用: {VENV_PY}，请检查 BASE_PYTHON / VENV_PATH 后先运行 venv 步骤")
    for s in steps:
        say(ctext("=" * 10 + " " + s, "cyan", bold=True))
        STEPS[s]()
    if steps == [k for k in STEPS if k != "launch"]:
        ok("全部就绪，运行 python comfyui_cn_setup.py launch 或双击 run_comfyui.bat")


if __name__ == "__main__":
    main()
