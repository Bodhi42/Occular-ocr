# Developer wheel checks

Use an isolated developer environment, an exact Git revision and a new output directory. Keep toolchains and build dependencies out of the end-user installation. Never publish a control build.

On Linux x86-64 use CPython, Rust stable with the locked crate graph, and Zig for manylinux. Install the pinned development packages in tools/build-requirements.txt and ziglang. Set CARGO_BUILD_JOBS=2 and set CANDIDATE to an unused PEP 440 development version for local checks.

```bash
python tools/native_wheels.py --dev "$CANDIDATE" --out dist --zig --compatibility manylinux_2_28
python -m twine check dist/*.whl
auditwheel show dist/*abi3*.whl
```

For local Windows x64 builds use an authorized Visual Studio 2022 developer shell with MSVC v143, SDK, Rust MSVC and an isolated, provisioned Python environment. Use a new RUNNER_TEMP. Verify the provenance and distribution rights for every runtime file separately before distribution. The Windows loader checks pinned hashes for files it loads from msvc-runtime. This technical check grants no redistribution rights. Do not bundle CRT files or install startup hooks.

```powershell
.\tools\windows_build.ps1 -DevVersion $env:CANDIDATE -Prepared -Jobs 2
```

Keep one universal wheel per version. Compare the universal artifacts produced on different hosts and inspect all wheel metadata before choosing a single file. Test resolution by package name and exact candidate version in new venvs outside the checkout. Include all compatible wheels in the search directory, keep the pip installation report, run pip check and perform real image and PDF recognition. Confirm runtime_info after recognition. Require OCCULAR_TEST_NATIVE=1 for native decoder tests. Also run in an environment with only the Python wheel. Validate the Windows fallback separately on a system without a preinstalled runtime. Do not release on the basis of an import or pip check alone.
## Release builds

Use a clean tagged or reviewed source revision and omit `--dev` in the Python builder.
On macOS ARM64, activate the native toolchain, set `MACOSX_DEPLOYMENT_TARGET=11.0` and run
`python tools/native_wheels.py --out dist`. Inspect the deployment target, dependencies and signature of the extension.
On Windows, run `python tools/native_wheels.py --out dist` from the prepared x64 MSVC environment.
Install by package name with dependencies, including the platform requirements in setup.py.
The development requirements file alone does not install the Windows runtime.

## Model preflight

The developer lock in tools/model-set.json pins one repository commit per source. It records both size and SHA256 for each runtime asset. Use a trusted checkout for the lock. The runtime still follows the existing lookup rules. Do not update old remote filenames in place. Prepare the next set under new immutable paths and validate it before changing any defaults.

Run `python tools/verify_models.py /path/to/kit/models` before packaging an independent offline tree. Add `--core` for the seven basic RU/EN files. The directory holds hub snapshots for OCR and UVDoc, root compact_lm.npz and unigrams.txt, and language-specific subdirectories for Cyrillic language models. This check uses no network. It accepts identical bytes in a previously prepared snapshot and rejects outside links. Verify the wheel metadata, bundled JSON, model input/output contracts, quality and offline behavior separately. Do not treat an untrusted pickle as safe because a checksum was supplied alongside it.


## Experimental handwriting

Keep the runtime manifest in occular/mc2.json separate from the existing printed revision lock.
See [model checksums](../docs/HTR_ONNX.md). Verify with the wheel installed outside the checkout.
Test on Windows with no preinstalled runtime, including ONNX Runtime import order and lifecycle checks.
