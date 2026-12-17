"""Dòng lệnh thống nhất: ``neu-aip run | serve | evaluate | figures | quality``.

Ví dụ::

    neu-aip run                         # chạy pipeline (2 chế độ), lưu bảng + artifact
    neu-aip serve --port 8000           # Web API + dashboard (nạp artifact, < 1 s)
    neu-aip evaluate benchmark --reps 3 # cấy bất thường bán tổng hợp
    neu-aip evaluate scale --rows 100000 1000000
    neu-aip figures --both              # sinh 10 biểu đồ cho báo cáo
    neu-aip quality                     # in báo cáo chất lượng dữ liệu
"""

from __future__ import annotations

import argparse
import json
import sys

from . import config as cfg


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        from .pipeline import main as run
        return run(rest)
    if cmd == "evaluate":
        from .evaluation import main as ev
        return ev(rest)
    if cmd == "figures":
        from .figures import main as fig
        return fig(rest)
    if cmd == "quality":
        from . import io_layer, preprocess, quality
        rep = quality.build_report(preprocess.build_grades(io_layer.load_grades()))
        print(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
        return 0
    if cmd == "serve":
        ap = argparse.ArgumentParser(prog="neu-aip serve")
        ap.add_argument("--host", default="127.0.0.1")
        ap.add_argument("--port", type=int, default=8000)
        args = ap.parse_args(rest)
        import uvicorn
        uvicorn.run("web.api:app", host=args.host, port=args.port,
                    app_dir=str(cfg.PROJECT_ROOT))
        return 0
    print(f"Lệnh không hợp lệ: {cmd}\n{__doc__}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
