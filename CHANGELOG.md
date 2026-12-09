# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This project uses [towncrier](https://towncrier.readthedocs.io/) and the changes for the upcoming release can be found in [changes](changes).

<!-- towncrier release notes start -->

## [mammos-ai 0.4.0](https://github.com/MaMMoS-project/mammos-ai/tree/0.4.0) – 2026-12-09

### Added

- Added interface methods for an inverse AI model that predicts intrinsic parameters Ms, A, and K1 from Hc, Mr, and BHmax. ([#47](https://github.com/MaMMoS-project/mammos-ai/pull/47))
- Added symbolic regression model `cube50_singlegrain_symbolic_regression_v1.0`. ([#55](https://github.com/MaMMoS-project/mammos-ai/pull/55))

### Changed

- Impose the beyond Stoner-Wohlfarth fixed-angle subpackage to use the entity `MagnetocrystallineAnisotropyConstantK1` and the letter `K1` instead of `Ku` and `K` as much as possible. Entities `UniaxialAnisotropyConstant` (`Ku`) are allowed but converted to `K1` internally. ([#49](https://github.com/MaMMoS-project/mammos-ai/pull/49))


## [mammos-ai 0.3.0](https://github.com/MaMMoS-project/mammos-ai/tree/0.3.0) – 2026-07-31

### Added

- Added version 1.0 of the BSW random forest models trained on the extended dataset. ([#43](https://github.com/MaMMoS-project/mammos-ai/pull/43))

### Changed

- ONNX model files are now downloaded from the MaMMoS Hugging Face model repository instead of being shipped inside the package. ([#37](https://github.com/MaMMoS-project/mammos-ai/pull/37))

### Fixed

- Predictions now also accept saturation magnetization entities as inputs for Ms. ([#52](https://github.com/MaMMoS-project/mammos-ai/pull/52))

### Misc

- Restructure the beyond Stoner-Wohlfarth fixed-angle subpackage so each model lives in its own module. ([#33](https://github.com/MaMMoS-project/mammos-ai/pull/33))


## [mammos-ai 0.2.0](https://github.com/MaMMoS-project/mammos-ai/tree/0.2.0) – 2025-12-11

### Added

- A new AI model which can predict extrinsic magnetic properties (Hc, Mr, BHmax) from the
  intrinsic micromagnetic parameters Ms, A and K has been added. ([#5](https://github.com/MaMMoS-project/mammos-ai/pull/5))
- Added metadata functions. ([#6](https://github.com/MaMMoS-project/mammos-ai/pull/6))

### Misc

- Use [towncrier](https://towncrier.readthedocs.io) to generate changelog from fragments. Each new PR must include a changelog fragment. ([#1](https://github.com/MaMMoS-project/mammos-ai/pull/1))
