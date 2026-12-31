#!/usr/bin/env python3
"""Merge the per-binary CycloneDX documents written by `cargo cyclonedx --describe binaries`
into one document for a release archive.

usage: merge-sbom.py <version> <target> <out.cdx.json> <in.cdx.json>...

The binaries become sub-components of one top-level `blocks` application component; library
components and dependency lists are united by `bom-ref`. Fails if an input is not CycloneDX or
the result lists no components, so an empty SBOM is never shipped.
"""
import json
import sys


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__, file=sys.stderr)
        return 2
    version, target, out, *inputs = sys.argv[1:]
    components, dependencies, tops, tools = {}, {}, [], None
    for path in inputs:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        if doc.get("bomFormat") != "CycloneDX":
            print(f"{path} is not a CycloneDX document", file=sys.stderr)
            return 1
        top = doc["metadata"]["component"]
        tops.append(top)
        tools = tools or doc["metadata"].get("tools")
        for c in doc.get("components", []):
            key = c.get("bom-ref") or f'{c["name"]}@{c.get("version", "")}'
            components.setdefault(key, c)
        for d in doc.get("dependencies", []):
            dependencies.setdefault(d["ref"], d)
    if not components:
        print("the merged SBOM would list no components", file=sys.stderr)
        return 1
    root = f"blocks-{version}-{target}"
    merged = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "bom-ref": root,
                "name": "blocks",
                "version": version,
                "properties": [{"name": "blocks:target", "value": target}],
                "components": tops,
            },
        },
        "components": list(components.values()),
        "dependencies": [
            {"ref": root, "dependsOn": [t["bom-ref"] for t in tops if "bom-ref" in t]}
        ]
        + list(dependencies.values()),
    }
    if tools:
        merged["metadata"]["tools"] = tools
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"SBOM: {len(merged['components'])} components from {len(tops)} binaries -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
