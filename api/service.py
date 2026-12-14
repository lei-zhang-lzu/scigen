from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("scigen-api")

_SC_ROOT = Path(__file__).resolve().parent.parent


def _default_python() -> str:
    """解析用于跑 generation.py 的解释器：优先 SCIGEN 专用 conda 环境。"""
    explicit = os.environ.get("SCIGEN_PYTHON", "").strip()
    if explicit:
        return explicit

    prefix = os.environ.get("CONDA_PREFIX", "").strip()
    if prefix:
        p = Path(prefix)
        if p.name.lower() == "scigen" and (p / "python.exe").is_file():
            return str(p / "python.exe")
        if p.name.lower() == "scigen" and (p / "bin" / "python").is_file():
            return str(p / "bin" / "python")

    roots: list[Path] = [
        Path(r"F:\Users\lzu\anaconda3"),
        Path.home() / "anaconda3",
        Path.home() / "miniconda3",
    ]
    conda_exe = os.environ.get("CONDA_EXE", "").strip()
    if conda_exe:
        # .../anaconda3/Scripts/conda.exe → anaconda3
        roots.insert(0, Path(conda_exe).resolve().parent.parent)

    candidates: list[Path] = []
    for root in roots:
        envs = root / "envs"
        for env_name in ("SCIGEN", "scigen"):
            candidates.append(envs / env_name / "python.exe")
            candidates.append(envs / env_name / "bin" / "python")
    candidates.append(_SC_ROOT / ".venv" / "Scripts" / "python.exe")
    candidates.append(_SC_ROOT / ".venv" / "bin" / "python")

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return str(candidate)
    return sys.executable

SC_NATM_RANGE: dict[str, list[int]] = {
    "tri": [1, 4],
    "hon": [1, 8],
    "kag": [1, 12],
    "sqr": [1, 4],
    "elt": [1, 8],
    "lieb": [1, 12],
    "van": [1, 20],
}

SC_LABELS: dict[str, str] = {
    "tri": "三角 (tri)",
    "hon": "蜂窝 (hon)",
    "kag": "Kagome (kag)",
    "sqr": "方形 (sqr)",
    "elt": "伸长三角 (elt)",
    "lieb": "Lieb (lieb)",
    "van": "无约束 (van)",
}

# 与 script/generation.py 默认及 kde_bond.pkl 常用键一致
DEFAULT_KNOWN_SPECIES = [
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Ru",
    "Nd",
    "Gd",
    "Tb",
    "Dy",
    "Yb",
]


def _normalize_species_list(known_species) -> list[str]:
    if known_species is None:
        return []
    if isinstance(known_species, str):
        raw = [
            p.strip()
            for p in known_species.replace("，", ",")
            .replace("；", ",")
            .replace(";", ",")
            .split(",")
            if p.strip()
        ]
    elif isinstance(known_species, (list, tuple)):
        raw = [str(x).strip() for x in known_species if str(x).strip()]
    else:
        raise ValueError("known_species 须为元素符号或符号列表")
    # 去重且保持顺序
    out: list[str] = []
    for s in raw:
        if s not in out:
            out.append(s)
    return out


def _validate_element_symbol(sym: str) -> None:
    if not (
        1 <= len(sym) <= 2
        and sym[0].isupper()
        and (len(sym) == 1 or sym[1].islower())
    ):
        raise ValueError(
            f"元素符号格式无效：「{sym}」。"
            "请用 Fe / Mn / Ti；铝为 Al（不是 AL）。"
        )


def _kde_species_keys() -> set[str]:
    """加载键长 KDE 支持的元素；失败时退回默认列表。"""
    try:
        import pickle

        path = _SC_ROOT / "data" / "kde_bond.pkl"
        with open(path, "rb") as f:
            return set(pickle.load(f).keys())
    except Exception:  # noqa: BLE001
        return set(DEFAULT_KNOWN_SPECIES)


@dataclass
class ScigenJob:
    job_id: str
    label: str
    sc: str
    known_species: str
    num_materials: int
    status: str = "pending"
    kind: str = "generate"  # generate | screen
    error: str | None = None
    cif_dir: Path | None = None
    run_time_sec: float | None = None
    source_job_id: str | None = None
    created: float = field(default_factory=time.time)
    composition: str | None = None
    pin_atom_types: bool = False
    bond_species: str | None = None
    natm_range: list[int] | None = None


class ScigenService:
    def __init__(self) -> None:
        self.scigen_root = Path(
            os.environ.get("SCIGEN_ROOT", str(_SC_ROOT))
        ).resolve()
        model_rel = os.environ.get("SCIGEN_MODEL_DIR", "models/mp_20")
        self.model_path = (self.scigen_root / model_rel).resolve()
        self.python_exe = _default_python()
        self.max_materials = int(os.environ.get("SCIGEN_MAX_MATERIALS", "20"))
        self._jobs: dict[str, ScigenJob] = {}
        self._lock = threading.Lock()

    def gpu_available(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            return False

    def list_sc_types(self) -> list[dict]:
        out = []
        for sc_id, natm in SC_NATM_RANGE.items():
            out.append(
                {
                    "id": sc_id,
                    "label": SC_LABELS.get(sc_id, sc_id),
                    "natm_min": natm[0],
                    "natm_max": natm[1],
                }
            )
        return out

    def list_known_species(self) -> list[str]:
        return sorted(_kde_species_keys())

    def _validate_ready(self) -> None:
        if not self.model_path.is_dir():
            raise RuntimeError(f"SCIGEN 模型目录不存在: {self.model_path}")
        ckpt = self.model_path / "last.ckpt"
        if not ckpt.is_file():
            alt = list(self.model_path.glob("*.ckpt"))
            if not alt:
                raise RuntimeError(f"未找到 checkpoint: {self.model_path}")

    def start_generate(
        self,
        sc: str,
        known_species,
        num_materials: int,
        frac_z: float,
        composition: str | None = None,
        pin_atom_types: bool = False,
        bond_species: str | None = None,
        natm_range=None,
    ) -> ScigenJob:
        sc = sc.strip().lower()
        if sc not in SC_NATM_RANGE:
            raise ValueError(f"不支持的结构类型: {sc}")
        species_list = _normalize_species_list(known_species)
        if not species_list:
            raise ValueError("known_species 不能为空")
        kde_keys = _kde_species_keys()
        for sym in species_list:
            _validate_element_symbol(sym)
            if sym not in kde_keys:
                options = ", ".join(sorted(kde_keys))
                if len(options) > 180:
                    options = ", ".join(sorted(kde_keys)[:24]) + "…"
                raise ValueError(f"不支持的约束元素「{sym}」。可选：{options}")
        composition = (composition or "").strip() or None
        bond_species = (bond_species or "").strip() or None
        if bond_species:
            _validate_element_symbol(bond_species)
            if bond_species not in kde_keys:
                raise ValueError(f"bond_species「{bond_species}」不在键长 KDE 表中")
        natm_override = None
        if natm_range is not None:
            try:
                lo, hi = int(natm_range[0]), int(natm_range[1])
            except (TypeError, ValueError, IndexError) as e:
                raise ValueError("natm_range 须为 [min, max] 两个整数") from e
            if lo < 1 or hi < lo or hi > 20:
                raise ValueError("natm_range 须满足 1 ≤ min ≤ max ≤ 20")
            natm_override = [lo, hi]
        if num_materials > self.max_materials:
            raise ValueError(f"单次最多生成 {self.max_materials} 个结构")

        self._validate_ready()

        job_id = uuid.uuid4().hex
        tag = time.strftime("%m%d_%H%M%S")
        label = f"mini_{sc}_{num_materials}_{tag}"
        species_label = ",".join(species_list)
        job = ScigenJob(
            job_id=job_id,
            label=label,
            sc=sc,
            known_species=species_label,
            num_materials=num_materials,
            composition=composition,
            pin_atom_types=bool(pin_atom_types),
            bond_species=bond_species,
            natm_range=natm_override,
        )
        with self._lock:
            self._jobs[job_id] = job

        threading.Thread(
            target=self._run_job,
            args=(job_id, sc, species_list, num_materials, frac_z),
            daemon=True,
            name=f"scigen-{job_id[:8]}",
        ).start()
        return job

    def _run_job(
        self,
        job_id: str,
        sc: str,
        species_list: list[str],
        num_materials: int,
        frac_z: float,
    ) -> None:
        job = self._jobs[job_id]
        job.status = "running"
        natm = job.natm_range or SC_NATM_RANGE[sc]
        batch_size = min(num_materials, 10)
        num_batches = max(1, (num_materials + batch_size - 1) // batch_size)

        gen_cmd = [
            self.python_exe,
            "script/generation.py",
            "--model_path",
            str(self.model_path),
            "--dataset",
            "mp_20",
            "--label",
            job.label,
            "--sc",
            sc,
            "--batch_size",
            str(batch_size),
            "--num_batches_to_samples",
            str(num_batches),
            "--natm_range",
            str(natm[0]),
            str(natm[1]),
            "--known_species",
            *species_list,
            "--frac_z",
            str(frac_z),
        ]
        if job.composition:
            gen_cmd += ["--composition", job.composition]
        if job.pin_atom_types:
            gen_cmd += ["--pin_atom_types", "true"]
        if job.bond_species:
            gen_cmd += ["--bond_species", job.bond_species]
        save_cmd = [
            self.python_exe,
            "script/save_cif.py",
            "--job_dir",
            os.environ.get("SCIGEN_MODEL_DIR", "models/mp_20"),
            "--label",
            job.label,
        ]
        env = self._subprocess_env()

        try:
            log.info("SCIGEN generate job=%s label=%s", job_id[:8], job.label)
            t0 = time.time()
            subprocess.run(
                gen_cmd,
                cwd=str(self.scigen_root),
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                save_cmd,
                cwd=str(self.scigen_root),
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            cif_dir = self.model_path / f"eval_gen_{job.label}"
            job.cif_dir = cif_dir
            job.run_time_sec = time.time() - t0
            job.status = "done"
            log.info("SCIGEN done job=%s structures=%s", job_id[:8], self._count_cifs(cif_dir))
        except subprocess.CalledProcessError as e:
            err = (e.stderr or e.stdout or str(e)).strip()
            job.status = "error"
            job.error = self._friendly_subprocess_error(err)
            log.exception("SCIGEN job failed job=%s", job_id[:8])
        except Exception as e:  # noqa: BLE001
            job.status = "error"
            job.error = str(e)
            log.exception("SCIGEN job failed job=%s", job_id[:8])

    def _subprocess_env(self) -> dict:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.scigen_root)
        # Windows: OpenMP 双份 / SMACT 读 UTF-8 数据
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        env.setdefault("PYTHONUTF8", "1")
        return env

    def _validate_screen_ready(self, screen_mag: bool, screen_thermo: bool) -> None:
        try:
            from config_scigen import stab_pred_name_A, stab_pred_name_B, mag_pred_name
            try:
                from config_scigen import thermo_pred_name
            except ImportError:
                thermo_pred_name = ""
            from config_scigen import gnn_eval_path
        except ImportError as e:
            raise RuntimeError("缺少 config_scigen.py，无法运行 GNN 筛选") from e

        gnn_root = Path(gnn_eval_path)
        if not gnn_root.is_absolute():
            gnn_root = self.scigen_root / gnn_root
        names = [stab_pred_name_A, stab_pred_name_B]
        if screen_thermo:
            if not thermo_pred_name:
                raise ValueError(
                    "screen_thermo=True 但未设置 thermo_pred_name（先训练或配置热力学 GNN）"
                )
            names.append(thermo_pred_name)
        if screen_mag:
            if not mag_pred_name:
                raise ValueError("screen_mag=True 但未设置 mag_pred_name")
            names.append(mag_pred_name)
        missing = []
        for name in names:
            if not (gnn_root / "models" / f"{name}.torch").is_file():
                missing.append(name)
        if missing:
            raise RuntimeError(
                "缺少 GNN 权重：" + ", ".join(missing)
                + f"（应放在 {gnn_root / 'models'}）"
            )

    def start_screen(
        self,
        source_job_id: str,
        screen_mag: bool = False,
        screen_thermo: bool = False,
    ) -> ScigenJob:
        try:
            source = self.get_job(source_job_id)
        except KeyError as e:
            raise ValueError(str(e)) from e
        if source.kind != "generate":
            raise ValueError("只能对生成任务发起 GNN 筛选")
        if source.status != "done":
            raise ValueError("生成任务尚未完成，无法筛选")
        pt_path = self.model_path / f"eval_gen_{source.label}.pt"
        if not pt_path.is_file():
            raise RuntimeError(f"未找到生成结果：{pt_path.name}")

        self._validate_screen_ready(screen_mag, screen_thermo)

        job_id = uuid.uuid4().hex
        job = ScigenJob(
            job_id=job_id,
            label=source.label,
            sc=source.sc,
            known_species=source.known_species,
            num_materials=source.num_materials,
            kind="screen",
            source_job_id=source_job_id,
        )
        with self._lock:
            self._jobs[job_id] = job

        threading.Thread(
            target=self._run_screen_job,
            args=(job_id, screen_mag, screen_thermo),
            daemon=True,
            name=f"scigen-screen-{job_id[:8]}",
        ).start()
        return job

    def _run_screen_job(
        self,
        job_id: str,
        screen_mag: bool,
        screen_thermo: bool,
    ) -> None:
        job = self._jobs[job_id]
        job.status = "running"
        model_rel = os.environ.get("SCIGEN_MODEL_DIR", "models/mp_20")
        cmd = [
            self.python_exe,
            "script/eval_screen.py",
            "--label",
            job.label,
            "--job_dir",
            model_rel,
            "--gen_cif",
            "True",
            "--screen_mag",
            "True" if screen_mag else "False",
            "--screen_thermo",
            "True" if screen_thermo else "False",
        ]
        env = self._subprocess_env()
        tags = ["filtered"]
        if screen_thermo:
            tags.append("thermo")
        if screen_mag:
            tags.append("mag")
        out_dir = self.model_path / f"gen_{job.label}_{'_'.join(tags)}"

        try:
            log.info(
                "SCIGEN screen job=%s label=%s mag=%s thermo=%s",
                job_id[:8],
                job.label,
                screen_mag,
                screen_thermo,
            )
            t0 = time.time()
            subprocess.run(
                cmd,
                cwd=str(self.scigen_root),
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            job.cif_dir = out_dir
            job.run_time_sec = time.time() - t0
            job.status = "done"
            log.info(
                "SCIGEN screen done job=%s kept=%s",
                job_id[:8],
                self._count_cifs(out_dir),
            )
        except subprocess.CalledProcessError as e:
            err = (e.stderr or e.stdout or str(e)).strip()
            job.status = "error"
            job.error = self._friendly_subprocess_error(err)
            log.exception("SCIGEN screen failed job=%s", job_id[:8])
        except Exception as e:  # noqa: BLE001
            job.status = "error"
            job.error = str(e)
            log.exception("SCIGEN screen failed job=%s", job_id[:8])

    @staticmethod
    def _friendly_subprocess_error(err: str) -> str:
        """把 traceback 收成小程序可读的短错误。"""
        text = (err or "").strip()
        if not text:
            return "SCIGEN 生成失败"
        # 优先提取末尾异常行
        for line in reversed(text.splitlines()):
            s = line.strip()
            if s.startswith("KeyError:"):
                bad = s.split(":", 1)[-1].strip().strip("'\"")
                return (
                    f"不支持的元素「{bad}」。"
                    "请从可选列表中多选（如 Fe / Mn / Co），并注意大小写。"
                )
            if s.startswith(("ValueError:", "RuntimeError:", "FileNotFoundError:")):
                return s[:500]
        return text[-800:]

    @staticmethod
    def _count_cifs(cif_dir: Path) -> int:
        if not cif_dir.is_dir():
            return 0
        return len(list(cif_dir.glob("*.cif")))

    def get_job(self, job_id: str) -> ScigenJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise KeyError(f"任务不存在: {job_id}")
        return job

    def list_structures(self, job_id: str) -> list[dict]:
        job = self.get_job(job_id)
        if job.status != "done" or not job.cif_dir or not job.cif_dir.is_dir():
            return []
        items = []
        for i, path in enumerate(sorted(job.cif_dir.glob("*.cif"))):
            formula, sg = self._read_cif_meta(path)
            items.append(
                {
                    "index": i + 1,
                    "filename": path.name,
                    "formula": formula,
                    "space_group": sg,
                }
            )
        return items

    @staticmethod
    def _read_cif_meta(path: Path) -> tuple[str | None, str | None]:
        try:
            from pymatgen.core import Structure

            struct = Structure.from_file(str(path))
            return struct.composition.reduced_formula, struct.get_space_group_info()[0]
        except Exception:  # noqa: BLE001
            return None, None

    def read_cif(self, job_id: str, index: int) -> tuple[str, str]:
        job = self.get_job(job_id)
        if job.status != "done" or not job.cif_dir:
            raise RuntimeError("任务尚未完成")
        files = sorted(job.cif_dir.glob("*.cif"))
        if index < 1 or index > len(files):
            raise IndexError(f"序号无效，共 {len(files)} 个结构")
        path = files[index - 1]
        return path.name, path.read_text(encoding="utf-8", errors="replace")
