# mammos-ai

`mammos-ai` provides pre-trained machine learning (ML) and artificial intelligence (AI) models.

| Description   | Badge                                                                                                                                                                                                                   |
|---------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Tests         | [![Test package](https://github.com/MaMMoS-project/mammos-ai/actions/workflows/test.yml/badge.svg)](https://github.com/MaMMoS-project/mammos-ai/actions/workflows/test.yml)                                             |
| Linting       | [![pre-commit.ci status](https://results.pre-commit.ci/badge/github/MaMMoS-project/mammos-ai/main.svg)](https://results.pre-commit.ci/latest/github/MaMMoS-project/mammos-ai/main)                                      |
| Releases      | [![PyPI version](https://badge.fury.io/py/mammos-ai.svg)](https://badge.fury.io/py/mammos-ai) [![Conda Version](https://img.shields.io/conda/vn/conda-forge/mammos-ai.svg)](https://anaconda.org/conda-forge/mammos-ai) |
| Documentation | [![Documentation](https://img.shields.io/badge/Docs-mammos--project.github.io%2Fmammos-blue)](https://mammos-project.github.io/mammos/index.html)                                                                       |
| Binder        | [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/mammos-project/mammos-ai/latest?urlpath=lab%2Ftree%2Fexamples)                                                                              |
| License       | [![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)                                                                                                                    |
| DOI           | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21717867.svg)](https://doi.org/10.5281/zenodo.21717867)                                                                                                             |
|               |                                                                                                                                                                                                                         |


## Try it in the cloud
Try `mammos-ai` without installing it locally by directly accessing it directly in the cloud
via Binder.

Simply click the badge in the table above to get started.

Sessions are temporary and may time out after a period of inactivity, and any files
created or modified during your session will not be saved.
To avoid losing your work, please remember to download any files you create or edit
before your session ends.

## Documentation

APIs and tutorials are available in the documentation. To access the documentation, use the badge in the table above.

## Installation

To install `mammos-ai`, you can use `pip install mammos-ai` inside a Python environment.
For more details refer to the documentation.

## Model files

`mammos-ai` downloads ONNX model files from the public Hugging Face model
repository [`mammos-project/mammos-ai-models`](https://huggingface.co/mammos-project/mammos-ai-models)
using `huggingface_hub`. The files are cached locally by Hugging Face Hub after
the first download. For information about e.g. cleaning the cache, refer to the
[Hugging Face Hub documentation](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache#manage-your-file-based-cache).

## How to cite

If you use `mammos-ai` in your research, please cite the following publication:

H. Fangohr et al., Toward a Magnetic Multiscale Modeling Suite (MaMMoS),
*IEEE Transactions on Magnetics*, vol. 62, no. 10, Art. no. 7001606, 2026,
doi: [10.1109/TMAG.2026.3689962](https://doi.org/10.1109/TMAG.2026.3689962).

```bibtex
@article{mammos2026,
  author={Fangohr, Hans and Holt, Samuel J. R. and Lang, Martin and Pathak, Swapneel and Petrocchi, Andrea and Adams, Michael and Hortschitz, Wilfried and Pile, Santa and Vishina, Alena and Hasan, M. Nur and Marchant, Georgia A. and Colnaghi, Timoteo and Winkler, Christina and Winkler, Jonas and Rigaut, William and Devillers, Thibaut and Le Berre, Pierre and Rahi, Camille and Dempsey, Nora M. and Woodcock, Thomas G. and Marek, Andreas and Herper, Heike C. and Schrefl, Thomas},
  journal={IEEE Transactions on Magnetics},
  title={Toward a Magnetic Multiscale Modeling Suite (MaMMoS)},
  year={2026},
  volume={62},
  number={10},
  pages={7001606-7001606},
  doi={10.1109/TMAG.2026.3689962},
  url={https://mammos-project.github.io}
}
```

The software is also archived on Zenodo. To cite it independently of a specific
release, use the Concept DOI:

C. Winkler et al., *mammos-ai* [Software], Zenodo, 2026,
doi: [10.5281/zenodo.21717867](https://doi.org/10.5281/zenodo.21717867).

```bibtex
@software{mammos_ai_zenodo,
  author={Winkler, Christina and Colnaghi, Timoteo and Marek, Andreas and Lang, Martin and Holt, Samuel and Petrocchi, Andrea and Adams, Michael and Pathak, Swapneel Amit and Fangohr, Hans},
  title={mammos-ai},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.21717867},
  url={https://github.com/MaMMoS-project/mammos-ai}
}
```

## Acknowledgements

This software has been supported by the European Union’s Horizon Europe research and innovation programme under grant agreement No 101135546 [MaMMoS](https://mammos-project.github.io/).
