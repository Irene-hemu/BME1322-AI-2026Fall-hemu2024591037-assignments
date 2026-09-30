"""稳定入口：默认启动 CLI；传入 --gui 启动图形界面。"""

import sys


if __name__ == "__main__":
    if sys.argv[1:] == ["--gui"]:
        from gui import main
    else:
        from main_cli import main

    main()
