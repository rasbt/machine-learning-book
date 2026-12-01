import sys

# The standalone check covers the Chapter 1 release candidate setup.
minimum_python = (3, 12) if __name__ == '__main__' else (3, 11)
if sys.version_info[:2] < minimum_python:
    minimum = '.'.join(map(str, minimum_python))
    print(f'[FAIL] We recommend Python {minimum} or newer but '
          f'found version {sys.version}')
else:
    print(f'[OK] Your Python version is {sys.version}')


def get_packages(pkgs):
    versions = []
    for p in pkgs:
        try:
            imported = __import__(p)
            try:
                versions.append(imported.__version__)
            except AttributeError:
                try:
                    versions.append(imported.version)
                except AttributeError:
                    try:
                        versions.append(imported.version_info)
                    except AttributeError:
                        versions.append('0.0')
        except ImportError:
            print(
                f'[FAIL]: {p} is not installed and/or cannot be imported.'
            )
            versions.append('N/A')
    return versions


def check_packages(d):
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:
        print('[FAIL] Install the book dependencies with uv sync.')
        return

    versions = get_packages(d.keys())

    for (pkg_name, suggested_ver), actual_ver in zip(d.items(), versions):
        if actual_ver == 'N/A':
            continue
        try:
            actual_version = Version(actual_ver)
        except (InvalidVersion, TypeError):
            print(
                f'[FAIL] {pkg_name} has an invalid version {actual_ver!r}.'
            )
            continue
        if actual_version < Version(suggested_ver):
            print(
                f'[FAIL] {pkg_name} {actual_ver}, please upgrade to '
                f'>= {suggested_ver}'
            )
        else:
            print(f'[OK] {pkg_name} {actual_ver}')


if __name__ == '__main__':
    d = {
        'numpy': '2.4.6',
        'scipy': '1.7.0',
        'matplotlib': '3.10.8',
        'sklearn': '1.10.0rc1',
        'pandas': '2.2.3',
        'torch': '2.7.1',
    }
    check_packages(d)
