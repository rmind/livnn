# livnn

**livnn** is a tiny neural network (NN) framework.

## Building

```shell
make -j8 lib        # builds the library
```

Debugging:
```shell
make -j8 tests      # builds and runs the tests (with DEBUG=1)
make debug	# build the application and tests
```

Test coverage:
```shell
make clean
make coverage
```

Set `NATIVE_OPTIMIZE` environment variable to compile with the maximum
optimizations for the host CPU.

For the coding style, please refer to the documentation
[here](https://github.com/rmind/stdc/blob/master/c_coding_style.md).

## Docker and pylivnn

Instead of setting up all the dependencies, it may be easier to use Docker
environment:  For the C library:
```shell
docker compose build lib
```

For the Python bindings:
```shell
docker compose build pylivnn
docker-compose run --rm lib bash -i
$ make tests  # runs pytest in virtualenv
```

## Source code organization

* [core](core/) — implements the main high-level components: NN object,
layer, tensor and weights interfaces, as well as high training and evaluation
logic.
  * [core/nnmath](core/nnmath/) — mathematical functions related to the
  neural networks (as opposed to general maths and statistics).
* [layers](layers) — implements convolutional, pooling, fully connected and
  other commonly used layers; this includes activation functions as well as
  other "meta" layers, which may not be formally defined as such, but are
  structurally cleaner to implement as layers.
  * [layers/nnmath](layers/nnmath/) — mathematical functions related to the
  neural networks, used by various layers.
  * [layers/subr](layers/subr/) — shared helpers or transformations supporting
  the logic in the layers.
* [dataset](dataset) — dataset loading (e.g. directory with images) and
  data augmentation.
* [image](image) — image transformations (e.g. resizing, normalizing).
* [math](math) — linear algebra and generic mathematical operations; also,
  primitives to abstract CPU and GPU computations.
* [storage](storage) — storing and loading of weights into/from a file.
* [vpu](vpu) — VPU ("Vector Processing Unit") abstracts GPU processing
  and the underlying implementation (OpenCL, CUDA, etc), providing a higher
  level interface.
* [subr](subr) — misc non-mathematical helpers or interfaces, e.g. data
  structures, file operations, operations on images, logging, etc.
* [tests](tests) - unit tests.

## Dependencies

Compiler with C23 support, e.g. gcc 15.0 or clang 19.0 or newer versions.

| Dependency | Debian package | Note |
| ---------- | -------------- | ---- |
| [BLIS](https://github.com/flame/blis) | `libblis64-dev` / `libblis64-4` | CPU |
| [OpenCL](https://github.com/opencl) | | GPU |
| [CLBlast](https://github.com/CNugteren/CLBlast) | `libclblast-dev` / `libclblast1`) | GPU |
| [libjpeg-turbo](https://libjpeg-turbo.org/) | `libjpeg62-turbo-dev` / `libjpeg62-turbo` | |
| [libspng](https://libspng.org/) | `libspng-dev` / `libspng0` | |
| [libvips](https://www.libvips.org/) | `libvips-dev` / `libvips42` | |
