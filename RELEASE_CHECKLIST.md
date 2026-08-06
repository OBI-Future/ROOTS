# Public release checklist

The project-owned source code is released under the MIT License. Data, model weights,
corpus files, and other external artifacts remain separate release-gated assets.

## Blocking approvals

- [x] The existing repository license and package metadata consistently specify the MIT License.
- [x] All code rights holders have authorized this publication, and the copyright notice in `LICENSE` has been confirmed.
- [x] The software version, repository URL, software author, and preprint citation metadata are recorded.
- [ ] Every Hugging Face artifact has a recorded source, immutable revision, SHA-256, and redistribution license.
- [ ] The visual and VL checkpoints have completed base-model and training-data rights review.
- [ ] The corpus and all dataset sources have completed redistribution and commercial-use review.
- [ ] Model and dataset cards contain verified evaluation results; placeholders are removed.

The MIT License covers project-owned source code only. It does not grant rights to datasets,
model weights, corpus content, or third-party materials.

## Mechanical gates

- [x] `python -m unittest discover -s tests -v` passes without private assets.
- [x] A wheel build succeeds and can be imported in a clean environment.
- [x] The reviewed source tree and wheel contain no weights, images, corpus text, local paths, or logs.
- [x] Static source-tree checks find no credential-like values, local paths, private assets, or oversized blobs.
- [x] Direct dependency license families are recorded, and no third-party package source is vendored.
- [ ] A resolved transitive dependency vulnerability audit, SBOM, and license scan pass for the release platform.
- [ ] All release-blocking asset placeholders are resolved.
- [x] Local CLI and Python inference entry points are covered by public synthetic tests and isolated import checks.
