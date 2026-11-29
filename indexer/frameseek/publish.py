"""Envoi de l'index sur le VPS : `frameseek publish --host user@serveur`.

1. Snapshots Qdrant (comme `frameseek export`).
2. Envoi par ssh + tar des seuls fichiers nouveaux ou modifiés (taille ou date différente) :
   pour chaque film, ce que l'API sert (meta, plans, images clés, miniatures, vidéo 720p),
   plus les encodeurs ONNX, les snapshots et deploy/compose.yml.
3. Sur le VPS : récupération de l'image, restauration des snapshots, redémarrage de l'app.
"""

from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path

from .pipeline import DATA

REMOTE = "/srv/frameseek"
SERVED = ("meta.json", "shots.json", "keyframes.json", "video.mp4")


def local_files(data: Path = DATA, compose: Path = Path("deploy/compose.yml")) -> dict[str, Path]:
    """Chemin sur le VPS (relatif à REMOTE) -> fichier local."""
    files = {"compose.yml": compose}
    for meta in sorted((data / "index").glob("*/meta.json")):
        d = meta.parent
        if not (d / "video.mp4").exists():  # indexation pas finie
            continue
        for name in SERVED:
            files[f"data/index/{d.name}/{name}"] = d / name
        for t in sorted((d / "thumbs").glob("*.jpg")):
            files[f"data/index/{d.name}/thumbs/{t.name}"] = t
    for m in sorted((data / "models").iterdir()):
        files[f"data/models/{m.name}"] = m
    for col in ("shots", "dialogue"):
        files[f"data/snapshots/{col}.snapshot"] = data / "export" / f"{col}.snapshot"
    return files


def changed(local: dict[str, Path], remote: dict[str, tuple[int, int]]) -> list[str]:
    """Fichiers absents du VPS ou différents (tar conserve la date : taille + date suffisent)."""
    out = []
    for rel, path in local.items():
        st = path.stat()
        if remote.get(rel) != (st.st_size, int(st.st_mtime)):
            out.append(rel)
    return out


def _ssh(host: str, cmd: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", host, cmd], check=True, **kw)


def remote_files(host: str) -> dict[str, tuple[int, int]]:
    out = _ssh(
        host,
        f"mkdir -p {REMOTE}/data && cd {REMOTE} && "
        "find compose.yml data -type f -printf '%p\\t%s\\t%T@\\n' 2>/dev/null; true",
        capture_output=True,
        text=True,
    ).stdout
    files = {}
    for line in out.splitlines():
        rel, size, mtime = line.split("\t")
        files[rel] = (int(size), int(float(mtime)))
    return files


def send(host: str, local: dict[str, Path], rels: list[str]) -> None:
    proc = subprocess.Popen(["ssh", host, f"tar -xf - -C {REMOTE}"], stdin=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
        for rel in rels:
            tar.add(local[rel], arcname=rel, recursive=False)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("échec de l'envoi (tar sur le VPS)")


def publish(host: str, log=print) -> None:
    from .store import export

    log("snapshots Qdrant…")
    export(DATA / "index", DATA / "export")
    local = local_files()
    todo = changed(local, remote_files(host))
    size = sum(local[r].stat().st_size for r in todo)
    log(f"{len(todo)} fichiers à envoyer ({size / 1e6:.0f} Mo)")
    if todo:
        send(host, local, todo)
    log("redémarrage sur le VPS…")
    _ssh(
        host,
        f"cd {REMOTE} && docker compose pull -q && docker compose up -d qdrant && "
        "docker compose run --rm --no-deps app frameseek restore && "
        "docker compose up -d && docker compose restart app",
    )
