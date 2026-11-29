"""Page de relecture des requêtes d'évaluation : data/review.html.

Pour chaque requête : le moment attendu (images, paroles, lien vers la vidéo) et les 5 premiers
résultats de la recherche par défaut. Interroge l'API qui doit tourner sur le port 8000 :
    uv run uvicorn main:app --app-dir api
    uv run python eval/review.py
"""

import html
import json
import urllib.parse
import urllib.request
from pathlib import Path

from frameseek.evaluate import hit_rank, load_queries

API = "http://localhost:8000"
INDEX = Path("data/index")
OUT = Path("data/review.html")


def tc(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def load_films() -> dict[str, dict]:
    films = {}
    for meta_path in INDEX.glob("*/meta.json"):
        d = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["shots"] = json.loads((d / "shots.json").read_text(encoding="utf-8"))
        meta["words"] = json.loads((d / "transcript.json").read_text(encoding="utf-8"))["words"]
        kfs = json.loads((d / "keyframes.json").read_text(encoding="utf-8"))
        meta["thumbs"] = {}
        for kf in kfs:
            meta["thumbs"].setdefault(kf["shot"], f"{API}/thumbs/{meta['id']}/{kf['file']}")
        films[meta["key"]] = meta
    return films


def target_html(t: dict, f: dict) -> str:
    shots = [i for i, (s, e) in enumerate(f["shots"]) if s < t["t_end"] and e > t["t_start"]]
    imgs = "".join(f'<img src="{f["thumbs"][i]}" alt="">' for i in shots if i in f["thumbs"])
    words = "".join(
        w["w"] for w in f["words"] if w["s"] < t["t_end"] + 0.5 and w["e"] > t["t_start"] - 0.5
    ).strip()
    said = f'<p class="said">« {html.escape(words)} »</p>' if words else ""
    url = f"{API}/media/{f['id']}.mp4#t={t['t_start']:.1f},{t['t_end']:.1f}"
    return (
        f'<div class="target"><p><b>{html.escape(f["title"])}</b>, de {tc(t["t_start"])} '
        f'à {tc(t["t_end"])} — <a href="{url}" target="_blank">voir le passage</a></p>'
        f'<div class="imgs">{imgs}</div>{said}</div>'
    )


def result_html(sc: dict, ok: bool) -> str:
    url = f"{API}{sc['video_url']}#t={sc['t_play']:.1f}"
    img = f'<img src="{API}{sc["thumb_url"]}" alt="">' if sc.get("thumb_url") else ""
    return (
        f'<a class="res{" ok" if ok else ""}" href="{url}" target="_blank">{img}'
        f"<span>{html.escape(sc['title'])} {tc(sc['t_start'])}</span></a>"
    )


def main() -> None:
    films = load_films()
    ids = {k: f["id"] for k, f in films.items()}
    cards = []
    for q in load_queries(Path("eval/queries.jsonl")):
        url = f"{API}/api/search?" + urllib.parse.urlencode({"q": q["text"], "limit": 5})
        scenes = json.load(urllib.request.urlopen(url))["scenes"]
        rank = hit_rank(scenes, q["targets"], ids)
        verdict = (
            f'<span class="v ok">Trouvé en position {rank + 1}</span>'
            if rank is not None
            else '<span class="v ko">Raté (pas dans les 5 premiers)</span>'
        )
        results = "".join(result_html(sc, hit_rank([sc], q["targets"], ids) == 0) for sc in scenes)
        targets = "".join(target_html(t, films[t["film"]]) for t in q["targets"])
        cards.append(
            f'<article data-miss="{int(rank is None)}"><header>'
            f'<label><input type="checkbox" value="{q["id"]}"> à revoir</label>'
            f'<span class="id">{q["id"]}</span>{verdict}</header>'
            f"<h2>{html.escape(q['text'])}</h2>"
            f"<h3>La bonne réponse</h3>{targets}"
            f'<h3>Ce que Frameseek a trouvé</h3><div class="imgs">{results}</div></article>'
        )
    OUT.write_text(PAGE.replace("{{cards}}", "\n".join(cards)), encoding="utf-8")
    print(f"{OUT} : {len(cards)} requêtes")


PAGE = """<!doctype html>
<html lang="fr"><meta charset="utf-8"><title>Relecture des requêtes — Frameseek</title>
<style>
body { font: 16px/1.5 system-ui, sans-serif; background: #e6e8e3; color: #16191d; margin: 0; }
main { max-width: 1000px; margin: auto; padding: 24px; }
.bar { position: sticky; top: 0; background: #e6e8e3; padding: 12px 0; display: flex;
  gap: 12px; align-items: center; flex-wrap: wrap; border-bottom: 1px solid #c8ccc4; }
:root { color-scheme: light; }
button { font: inherit; color: inherit; padding: 6px 12px; border: 1px solid #16191d;
  background: #f6f7f3;
  cursor: pointer; }
article { background: #f6f7f3; margin: 20px 0; padding: 16px 20px; }
header { display: flex; gap: 16px; align-items: center; color: #585e65; }
h2 { margin: 8px 0 12px; font-size: 22px; }
h3 { font-size: 14px; color: #585e65; margin: 16px 0 6px; font-weight: 600; }
.v { font-weight: 600; } .v.ok { color: #0e6e78; } .v.ko { color: #b3261e; }
.imgs { display: flex; gap: 6px; flex-wrap: wrap; }
.imgs img { height: 84px; }
.said { font-style: italic; color: #8a2d62; margin: 6px 0 0; }
.target p { margin: 0 0 6px; }
.res { display: flex; flex-direction: column; font-size: 13px; color: #585e65;
  text-decoration: none; border: 3px solid transparent; }
.res.ok { border-color: #0e6e78; }
.hide { display: none; }
</style>
<main>
<h1>Relecture des requêtes</h1>
<p>Pour chaque question : est-ce que quelqu'un la taperait vraiment ? Est-ce que « la bonne
réponse » est vraiment la bonne ? Coche « à revoir » quand quelque chose cloche, puis copie la
liste et colle-la dans la conversation. Encadré bleu : résultat qui tombe sur la bonne réponse.</p>
<div class="bar">
  <button id="all">Toutes</button><button id="miss">Seulement les ratées</button>
  <button id="copy">Copier la liste à revoir</button><span id="msg"></span>
</div>
{{cards}}
</main>
<script>
const arts = [...document.querySelectorAll('article')];
document.getElementById('all').onclick = () => arts.forEach(a => a.classList.remove('hide'));
document.getElementById('miss').onclick = () =>
  arts.forEach(a => a.classList.toggle('hide', a.dataset.miss !== '1'));
document.getElementById('copy').onclick = async () => {
  const ids = [...document.querySelectorAll('input:checked')].map(i => i.value).join(', ');
  await navigator.clipboard.writeText(ids || '(aucune)');
  document.getElementById('msg').textContent = ids ? 'Copié : ' + ids : 'Rien de coché';
};
</script>
</html>
"""

if __name__ == "__main__":
    main()
