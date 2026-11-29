import argparse
import sys
import tomllib
from pathlib import Path

from .pipeline import DATA, Film


def load_corpus(path: Path) -> list[Film]:
    films = tomllib.loads(path.read_text(encoding="utf-8"))["films"]
    return [Film(key=k, **{**v, "file": Path(v["file"])}) for k, v in films.items()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="frameseek")
    parser.add_argument("--corpus", type=Path, default=Path("corpus.toml"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_index = sub.add_parser("index", help="indexer les films du corpus (tous par défaut)")
    p_index.add_argument("keys", nargs="*", help="clés du corpus, par ex. sintel")
    p_export = sub.add_parser("export", help="snapshots Qdrant + miniatures pour le VPS")
    p_export.add_argument("--out", type=Path, default=DATA / "export")
    p_eval = sub.add_parser(
        "eval", help="mesurer les variantes de recherche sur eval/queries.jsonl"
    )
    p_eval.add_argument("--config", nargs="*", help="variantes à lancer (toutes par défaut)")
    p_eval.add_argument("--queries", type=Path, default=Path("eval/queries.jsonl"))
    p_eval.add_argument("--out", type=Path, default=Path("eval/results"))
    args = parser.parse_args(argv)

    if args.cmd == "eval":
        from .evaluate import CONFIGS, evaluate

        names = args.config or list(CONFIGS)
        unknown = set(names) - set(CONFIGS)
        if unknown:
            print(f"variantes inconnues : {', '.join(sorted(unknown))}", file=sys.stderr)
            print(f"disponibles : {', '.join(CONFIGS)}", file=sys.stderr)
            return 2
        from .search import Searcher

        evaluate(Searcher(DATA / "index"), args.queries, args.out, names)
        return 0

    if args.cmd == "export":
        from .store import export

        for p in export(DATA / "index", args.out):
            print(p)
        return 0

    corpus = load_corpus(args.corpus)
    unknown = set(args.keys) - {f.key for f in corpus}
    if unknown:
        print(f"inconnu dans {args.corpus} : {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    films = [f for f in corpus if not args.keys or f.key in args.keys]
    missing = [f for f in films if not f.file.exists()]
    if missing:
        print("fichiers absents : " + ", ".join(str(f.file) for f in missing), file=sys.stderr)
        return 2

    from .pipeline import index_film

    for film in films:
        index_film(film)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
