# AGENTS.md

Setup, commands, layout and style are in `CONTRIBUTING.md`; read it first.

## Checks

- `prove -l t/` after every change; `author/lint.sh` (run `author/lint.sh --fix`
  to apply perltidy) and `minil test --release` before committing.
- GPU tests skip silently without CUDA::DriverAPI or a device. A pass on a
  machine without a GPU, including CI, only proves the perl engine. Check
  `perl -MCUDA::DriverAPI -e1` first when GPU work matters.

## Decisions and pitfalls

- Kernels have no implicit variables (the maintainer's decision): they read
  the thread index with `my ($i, $j) = thread_index();` and the grid size with
  `grid_size()`, whose number of variables is the grid's dimensions (there is
  no `dim` option). `run` returns the arrays named by `returns` (formerly
  `retval`). Removed options are reported through
  `PerCUDA::Data::removed_option` at every entry point.
- Versions are dotted Semantic Versioning, `v0.0.1` first (the maintainer's
  decision; see VERSIONING in `lib/PerCUDA.pm`). Never write a decimal
  version such as `0.02`: version.pm reads it as `v0.20.0`. Releases go
  through GitHub Actions: `tagpr.yml` keeps a release pull request open that
  runs `minil prepare` with the next version (patch by default; label it
  `tagpr:minor` or `tagpr:major`); merging it tags the release and
  `release.yml` uploads the tarball to PAUSE (secret `PAUSE_TOKEN`,
  environment `release`). Do not run `minil release` by hand.
- English only (the maintainer's decision): code, docs, commit messages, pull
  requests and issues. `author/check-english.pl` flags Japanese text in files
  (run by `author/lint.sh`, the pre-commit hook on staged files and
  `xt/release-content.t`) and, with `--commits`, in commit messages (run by
  `author/lint.sh` only).
- No experimental Perl features (the maintainer's decision); stable `use v5.40`
  features only.
- The perl engine gives exactly the GPU's results in `mode => 'compat'` (apart from math functions)
  (the maintainer's decision): single precision rounding after every
  operation, 32-bit integer wrap, inf/nan on division by zero, C-like
  conversions. Any change to `CodeGen::CUDA` needs the matching change in
  `CodeGen::Perl`; `t/04_semantics.t`, `t/05_mandelbrot.t` and
  `t/06_parity.t` compare the engines exactly.
- `mode` (the maintainer's decision): `fast` and `compat` keep the GPU at full
  speed with CUDA's math functions; `exact` trades GPU speed for bit-identical
  results by using `PerCUDA::Math` on both engines. Never let `exact` call a
  CUDA math function, and never use anything but + - * /, floor, fabs, ldexp
  and frexp inside `PerCUDA::Math` (CUDA's `expf` uses an irreproducible
  hardware approximation). Each function there is one syntax tree rendered to
  both CUDA and Perl; change the tree, not one rendering. `t/12_math.t`
  checks bit identity and accuracy.
- Reductions (`PerCUDA::Reduce`) use one fixed two-pass tree; the perl engine
  replays the same order (`replay`), which is what makes float sums
  identical. Change the CUDA kernel and `replay` together.
- `random()` must stay integer-only (triple32 chain) in both
  `CodeGen::CUDA`'s prelude and `PerCUDA::Runtime`; the perl side computes
  unsigned 32-bit products with `_mul32` to avoid 64-bit overflow.
- `check => 1` routes every array access through `percuda_at` (CUDA) and
  `PerCUDA::Runtime::at` (Perl); both report through
  `PerCUDA::Engine::out_of_range` so the messages match. With check, the
  kernel ABI also passes dimension 0 of each array and an error buffer
  (`kernel_params($check)`). Keep check-free code identical to before: it
  must cost nothing when off.
- Errors raised inside the engines use `@CARP_NOT` so that they point at the
  caller of `run`; generated kernel packages declare it too.
- The GPU code is compiled with `--fmad=false`; fused multiply-add would break
  the exact match. `--std=c++17` fixes the order of evaluation of `=`;
  `Analyzer::_check_sequencing` rejects every other unsequenced change of a
  variable or array (`$x + $x++`), which C++ leaves undefined.
- The CUDA code must never rely on C++ undefined behavior: NVRTC exploits it
  when it sees constants (it folded `a + 1 > a` to true). Int `+ - *`,
  negation and `++ --` go through `percuda_add`/`sub`/`mul`/`neg`/`inc`,
  shifts through `percuda_shl`/`shr`, float to int through `percuda_f2i` and
  `percuda_f2ll` (saturating, nan as 0); `CodeGen::Perl` and
  `PerCUDA::Runtime` mirror each one, and `t/19_int_semantics.t` pins the
  values with literal and run-time operands. Index flattening stays signed.
- The kernel ABI is defined once, in `PerCUDA::Analyzer::kernel_params`; the
  CUDA generator and the GPU engine both follow it.
- The last Perl axis is CUDA's x axis (coalesced access); launch dimensions
  in `Engine::GPU` are reversed accordingly.
- `Build.PL`, `META.json`, `README.md` are generated: edit `cpanfile`,
  `minil.toml` or the POD in `lib/PerCUDA.pm`, then `minil build`. Minilla
  does not copy dotfiles into its build directory, so author-test config
  lives in `xt/` (e.g. `xt/perlcriticrc`). perltidy skips the generated
  `Build.PL`; never reformat it.
- PDL is optional (the maintainer's decision): array arguments take nested
  arrays or ndarrays, nothing in `lib/` loads PDL (ndarrays are detected with
  `PerCUDA::Data::is_ndarray`), and `t/09_without_pdl.t` hides it. Dimensions
  are outermost first everywhere in PerCUDA and CUDA::DriverAPI, the reverse
  of `$ndarray->dims`; never transpose, and never convert nested arrays to
  ndarrays internally (slower than `write_array`).
- `PerCUDA::Analyzer` proves which work can be skipped: `covered` arrays
  (never read, stored unconditionally by every thread into its own element)
  are not uploaded, and `writes_own_rows` kernels may be split across
  `perl_processes` processes. Keep those proofs conservative; `t/02_codegen.t` and
  `t/06_parity.t` hold the counterexamples.
- `PerCUDA::Array` (device arrays) is used in place on both engines: no
  copies, no conversion, writes visible even outside `returns`, and `run`
  returns without waiting on the GPU. Engine code must check `device` in the
  layout before any nested-array or ndarray handling.
- `perl_processes` forks: children must leave with `POSIX::_exit` so that they run
  no END blocks or destructors (e.g. of the CUDA context) of the parent.
  Workers fork each other as a tree (forking a large process is slow), each
  waits for its own children, and the parent reads every pipe before waiting
  (exits of large processes are slow too).
- All runners for a device share one CUDA context, so a sticky kernel error
  breaks every runner in the process.
- The driver loads code lazily: a broken cache entry loads fine and fails at
  the first kernel lookup in `run`, where `Engine::GPU` recompiles and
  retries once.
- CUDA::DriverAPI (papix/CUDA-DriverAPI) is developed alongside; the GPU
  engine uses its object API: `CUDA::DriverAPI->device` and `device_count`,
  the device's `buffer`, `compile`, `load`, `compute_capability`, `name`,
  `ordinal`, `memory_info` and `synchronize`, the buffer's `write_array`,
  `read_array`, `write`, `fill`, `slice`, `copy_from`, `device` and `size`,
  and `$program->kernel($name)->launch(grid =>, block =>, shared =>, args =>)`
  with buffers and `[type => value]` arguments; errors are
  `CUDA::DriverAPI::Error` objects (match `->name`, not the message). Check
  its POD before relying on anything else.
- Every `PerCUDA::Array` operation (`set`, `fill`, `copy_from`, `clone`)
  exists on both engines with the conversions of `PerCUDA->array`;
  `t/18_device.t` compares them exactly. The occupancy API
  (`suggested_block_size`) was measured and gave no gain over the fixed
  block table (2026-12-03); streams and asynchronous copies are not used.
