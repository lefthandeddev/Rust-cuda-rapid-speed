# Third-party source

- [Kronos](https://github.com/shiyu-coder/Kronos), revision 67b630e67f6a18c9e9be918d9b4337c960db1e9a. The model architecture and inference semantics were ported from its Python implementation. The original MIT notice is in LICENSE.
- [tch-rs](https://github.com/LaurentMazare/tch-rs), revision 2f7d64140e4293799c41f1cb90b9023a32cdebd7. Rust uses tch 0.23.0. The included torch-sys 0.23.0 bridge adds local compatibility for LibTorch 2.13.0 on Windows. The compatibility changes use C++20 with MSVC, avoid a reserved C++ identifier in the bridge, and return errors for removed named-tensor operations. The dependency's MIT and Apache notices, and the notices in its bundled headers, are retained.
- The comparison uses an external checkout of [Kronos PR #393](https://github.com/shiyu-coder/Kronos/pull/393) at 6189b25227ea700edd90f303ffa97235d9d6c86c. The Python file in benchmarks adapts the unmodified upstream sampler to the Rust benchmark pipe.
- Model weights, CUDA SDK components, and runtime DLLs are obtained separately from their respective publishers. The source package contains the public checkpoint revision and hash pins.
- The MIT notices retain the original Kronos copyright and attribute new contributions to the public contributor identity lefthandeddev.
