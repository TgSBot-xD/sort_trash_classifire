import sys
from importlib.metadata import packages_distributions, version


def initial_spec_project():
    pkg_map = packages_distributions()

    used_packages = set()
    for module_name in sys.modules:
        root_module = module_name.split(".")[0]
        if root_module in pkg_map:
            used_packages.update(pkg_map[root_module])

    for pkg in sorted(used_packages, key=str.lower):
        print(f"{pkg}=={version(pkg)}")


if __name__ == "__main__":
    pass
