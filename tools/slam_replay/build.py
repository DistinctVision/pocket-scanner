"""Build the desktop bridge and an isolated Stella 0.7.0 toolchain."""

import argparse
import os
import platform
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pocket-scanner" / "slam-replay"


def download(url: str, output: Path) -> Path:
    """Reuse a cached file or rename a completed download into place."""
    if not output.is_file():
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_suffix(output.suffix + ".part")
        print(f"Downloading {output.name}", flush=True)
        try:
            subprocess.run([
                "curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                "--output", str(partial), url,
            ], check=True)
        except subprocess.CalledProcessError as error:
            raise OSError(f"Could not download {output.name}") from error
        partial.replace(output)
    return output


def build(source: Path, directory: Path, jobs: int, *options: str, install: bool = False) -> None:
    """Configure a Ninja release build, compile it and optionally install it."""
    subprocess.run([
        "cmake", "-S", str(source), "-B", str(directory), "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5", *options,
    ], check=True)
    subprocess.run(["cmake", "--build", str(directory), "--parallel", str(jobs)], check=True)
    if install:
        subprocess.run(["cmake", "--install", str(directory)], check=True)


def clone(url: str, tag: str, destination: Path) -> None:
    """Shallow-clone a pinned tag if the cache directory is absent."""
    if not destination.is_dir():
        subprocess.run([
            "git", "clone", "--depth", "1", "--branch", tag, url, str(destination),
        ], check=True)


def brew_prefix(package: str) -> Path:
    """Locate an installed Homebrew dependency or report the missing formula."""
    path = Path(subprocess.check_output(["brew", "--prefix", package], text=True).strip())
    if not path.is_dir():
        raise FileNotFoundError(f"Install the Homebrew formula {package} before building")
    return path


def desktop_options(prefix: Path) -> list[str]:
    """Build CMake search paths and platform-specific OpenMP options."""
    prefixes = [prefix]
    options = []
    if platform.system() == "Darwin":
        opencv = brew_prefix("opencv@4")
        openmp = brew_prefix("libomp")
        prefixes.extend([brew_prefix("suite-sparse"), openmp])
        options.extend([
            f"-DOpenCV_DIR={opencv}/lib/cmake/opencv4",
            f"-DOpenMP_CXX_FLAGS=-Xpreprocessor -fopenmp -I{openmp}/include",
            "-DOpenMP_CXX_LIB_NAMES=omp",
            f"-DOpenMP_omp_LIBRARY={openmp}/lib/libomp.dylib",
        ])
    return ["-DCMAKE_PREFIX_PATH=" + ";".join(map(str, prefixes)), *options]


def install_stella(cache: Path, prefix: Path, jobs: int, options: list[str]) -> None:
    """Build pinned Stella dependencies and patch the cached checkout for headless replay."""
    install = f"-DCMAKE_INSTALL_PREFIX={prefix}"
    eigen = cache / "eigen-3.4.0"
    if not (prefix / "share/eigen3/cmake/Eigen3Config.cmake").is_file():
        archive = download(
            "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz",
            cache / "eigen-3.4.0.tar.gz",
        )
        with tarfile.open(archive, "r:gz") as archive_file:
            archive_file.extractall(cache, filter="data")
        build(eigen, cache / "build-eigen", jobs, install, "-DBUILD_TESTING=OFF",
              "-DEIGEN_BUILD_DOC=OFF", install=True)

    yaml = cache / "yaml-cpp"
    if not (prefix / "lib/cmake/yaml-cpp/yaml-cpp-config.cmake").is_file():
        clone("https://github.com/jbeder/yaml-cpp.git", "0.8.0", yaml)
        build(yaml, cache / "build-yaml", jobs, install, "-DYAML_BUILD_SHARED_LIBS=ON",
              "-DYAML_CPP_BUILD_TESTS=OFF", "-DYAML_CPP_BUILD_TOOLS=OFF", install=True)

    g2o = cache / "g2o"
    if not (prefix / "lib/cmake/g2o/g2oConfig.cmake").is_file():
        clone("https://github.com/RainerKuemmerle/g2o.git", "20230223_git", g2o)
        build(g2o, cache / "build-g2o", jobs, install, *options,
              "-DG2O_USE_CHOLMOD=OFF", "-DG2O_USE_CSPARSE=ON", "-DG2O_USE_OPENGL=OFF",
              "-DG2O_USE_OPENMP=OFF", "-DG2O_BUILD_APPS=OFF", "-DG2O_BUILD_EXAMPLES=OFF",
              "-DG2O_BUILD_LINKED_APPS=OFF", "-DG2O_BUILD_SLAM2D_TYPES=OFF",
              "-DG2O_BUILD_SCLAM2D_TYPES=OFF", install=True)

    stella = cache / "stella"
    clone("https://github.com/stella-cv/stella_vslam.git", "0.7.0", stella)
    subprocess.run(["git", "-C", str(stella), "submodule", "update", "--init", "--depth", "1"], check=True)
    # Adapt the pinned build files to current CMake targets and headless OpenCV.
    # These edits affect only the clone in the replay cache.
    cmake = stella / "src/stella_vslam/CMakeLists.txt"
    source = cmake.read_text()
    source = source.replace("                      yaml-cpp\n", "                      yaml-cpp::yaml-cpp\n")
    source = "\n".join(line for line in source.split("\n") if not any(token in line for token in (
        "target_compile_options(${PROJECT_NAME} PRIVATE ${OpenMP_CXX_FLAGS})",
        ":opencv_objdetect>",
        ":opencv_aruco>",
    )))
    cmake.write_text(source)
    cmake = stella / "3rd/FBoW/CMakeLists.txt"
    cmake.write_text(cmake.read_text().replace("        opencv_highgui\n", ""))
    build(stella, cache / "build-stella", jobs, install, *options, "-DUSE_OPENMP=ON",
          "-DUSE_ARUCO=OFF", "-DDETERMINISTIC=ON", "-DUSE_AVX=OFF", install=True)


def native_library(cache: Path) -> Path:
    """Return the platform-specific path to the replay bridge in the build cache."""
    extension = ".dylib" if platform.system() == "Darwin" else ".so"
    return cache / "native" / ("libpocket_slam_replay" + extension)


def main() -> None:
    """Build the desktop replay library and print its path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--stella-prefix", type=Path, help="Reuse an installed Stella 0.7.0 prefix")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cache = args.cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    prefix = args.stella_prefix.expanduser().resolve() if args.stella_prefix else cache / "prefix"
    try:
        options = desktop_options(prefix)
        if args.stella_prefix is None and not (prefix / "lib/cmake/stella_vslam/stella_vslamConfig.cmake").is_file():
            install_stella(cache, prefix, args.jobs, options)
        build(HERE, cache / "native", args.jobs, *options)
    except (OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Desktop build failed: {error}\n")
    print(native_library(cache))


if __name__ == "__main__":
    main()
