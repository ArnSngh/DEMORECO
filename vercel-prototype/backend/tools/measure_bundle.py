import sysconfig
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def total_size(paths: list[Path]) -> int:
    return sum(path.stat().st_size for path in paths if path.is_file())


def main() -> None:
    site_packages = Path(sysconfig.get_paths()["purelib"])
    dependency_files = [
        path for path in site_packages.rglob("*") if path.is_file()
    ]
    runtime_files = [
        path
        for path in BACKEND_ROOT.glob("*.py")
        if path.name != "sitecustomize.py"
    ]
    runtime_files.extend(
        path
        for folder in ("data", "templates", "static")
        for path in (BACKEND_ROOT / folder).rglob("*")
        if path.is_file()
    )
    dependencies_bytes = total_size(dependency_files)
    runtime_bytes = total_size(runtime_files)
    combined_bytes = dependencies_bytes + runtime_bytes
    print(
        f"Linux installed site-packages: {dependencies_bytes / 1024**3:.3f} GiB "
        f"({len(dependency_files)} files)"
    )
    print(
        f"Vercel function source/data/assets: {runtime_bytes / 1024**2:.2f} MiB "
        f"({len(runtime_files)} files)"
    )
    print(
        f"Uncompressed bundle upper bound before Vercel runtime: "
        f"{combined_bytes / 1024**3:.3f} GiB"
    )
    if combined_bytes >= 5 * 1024**3:
        raise SystemExit("Function package exceeds the 5 GiB Large Functions limit.")


if __name__ == "__main__":
    main()
