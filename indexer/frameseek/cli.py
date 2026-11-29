import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="frameseek")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="Indexer un film (phase 2)").add_argument("film")
    args = parser.parse_args(argv)
    print(f"{args.cmd}: pas encore implémenté")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
