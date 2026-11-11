# Source preparation notes

This tree is the source-only, integrated DAIR/RCooper version prepared from the supplied bev.zip.
The integration overlay has already been applied. Installation instructions in README.md are for migrating an existing original repository; they are not required again in this tree.

Included: core mmdet3d sources (including C++/CUDA source), dataset configurations, evaluation code, scripts, tools, pypcd source, setup files, README, and integration checks/documentation.

Excluded: pretrained/trained weights, datasets, prediction PKLs, binaries, compiled extensions, build products, caches, historical duplicate dataset/evaluator folders, and the bundled TensorRT source tree. PTQ/deployment dependencies must be supplied separately in the original compatible environment.

Existing source copyright and license notices are preserved. No new project-wide license is asserted here; review upstream obligations before any future public release.

Unit tests and source checks do not constitute a real-data GPU evaluation or verification against an official benchmark implementation.
