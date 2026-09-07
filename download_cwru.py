#!/usr/bin/env python3

from cwru.cwru import CWRU


if __name__ == '__main__':

    for rpm in [
        "1797",
        # "1772",
        # "1750",
        # "1730"
    ]:
        print(f"\n{'=' * 60}")
        print(f"开始下载 RPM: {rpm}")
        print(f"{'=' * 60}")

        try:
            CWRU(
                "12DriveEndFault",
                rpm,
                384,
                "Datasets"
            )

            print(f"[OK] RPM {rpm} 下载完成")

        except Exception as e:
            print(f"[ERROR] RPM {rpm} 下载失败")
            print(f"       {type(e).__name__}: {e}")
