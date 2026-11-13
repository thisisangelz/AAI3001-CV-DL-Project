"""Capture portable package pins from the existing local training environment."""
import importlib.metadata as metadata
from pathlib import Path


def main():
    excluded = {"pip", "setuptools", "wheel", "pywin32", "win-inet-pton", "pyside6", "shiboken6"}
    names = {d.metadata["Name"].lower().replace("_", "-")
             for d in metadata.distributions() if d.metadata["Name"]}
    # Multiple installations can be visible on sys.path. Match Python's first
    # resolved distribution, rather than overwriting it with a later duplicate.
    packages = {name: metadata.version(name) for name in names}
    # The local environment's only pip-check failures are this unrelated mismatch.
    packages["opentelemetry-api"] = packages["opentelemetry-sdk"]
    path = Path(__file__).with_name("constraints-linux.txt")
    lines = ["# Generated from cvdl; constraints do not install unrelated packages.",
             "# Windows-only packages excluded; OpenTelemetry API aligned to its SDK."]
    lines += [f"{name}=={version}" for name, version in sorted(packages.items()) if name not in excluded]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)-2} portable constraints: {path}")


if __name__ == "__main__":
    main()
