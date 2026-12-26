# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic
Versioning](http://semver.org/spec/v2.0.0.html).

## [WIP]

This release is WIP

### Added

- Add experimental [submission profiling](docs/profiling.md). Call `experimental::enable_profiling()` on all nodes
  before runtime initialization to obtain a `local_event` from `queue::submit` with scheduling, transfer and execution
  timestamps. Use `experimental::aggregate_event` or `experimental::aggregate_events` to collect timings across nodes

### Changed

- Attempting to re-initialize the runtime after `runtime::shutdown()` now throws `std::logic_error`, including in builds without MPI

### Fixed

- Fix a race between the scheduler's final submission and destruction of the executor during runtime shutdown
- Synchronize task graph pruning with the scheduler and executor to avoid a data race when reclaiming tasks after an epoch or horizon
- Allow all nodes to retry initialization if device selection fails on every node. 
  Keep MPI initialized until shutdown or normal application exit
- Skip native timings on devices without SYCL queue profiling support or when a diagnostic query fails, 
  and avoid reporting Tracy throughput for zero-duration operations

### Internal

- Check mock allocations on the test thread and keep verification data alive for asynchronous tasks in the system benchmarks

## [0.7.1] - 2026-09-02

This minor release focuses mainly on compatibility with Windows including some longstanding bugfixes as drive by.

We recommend using the following SYCL version with this release: 

- DPC++: ad494e9d or newer
- AdaptiveCpp (formerly hipSYCL): v24.06
- SimSYCL: master

See our [platform support guide](docs/platform-support.md) for a complete list of all officially supported configurations.

### Added

- Add preliminary support for thread affinity on Windows by emulating the POSIX interface (#338)

### Fixed
- Fix a missing return statement for the `buffer_snapshot` move assignment operator (#335)
- Re-enable Windows support by fixing a range of Windows-specific and dependency-related issues (#336)

### Internal

- Adapt tests for Windows by disabling implementation-dependent graph printing tests and increasing tolerances for executor timing tests (#337)
- Add automated CI compilation and testing of Celerity for Windows with clang-cl (#341)

## [0.7.0] - 2025-08-18

This release includes changes that may require adjustments when upgrading:
- Celerity now requires C++20
- `celerity::distr_queue` has been replaced by `celerity::queue`.
  Multiple instances of `celerity::queue` are now supported, with behavior more closely aligned with SYCL.
- Buffer access handling has been refactored: celerity::access_mode is now a dedicated enum.
  Using `sycl::access_mode` on Celerity buffers is no longer supported.
- Coordinate-list constructors of `access::neighborhood` have been deprecated in favor of the `range` overload.
- We recommend performing a clean build when updating Celerity to ensure all updated submodule dependencies are properly propagated.

We recommend using the following SYCL versions with this release:

- DPC++: ad494e9d or newer
- AdaptiveCpp (formerly hipSYCL): v24.06
- SimSYCL: master

See our [platform support guide](docs/platform-support.md) for a complete list of all officially supported configurations.

### Added

- Support builds for single-node multi-device setups without MPI by specifying `-DCELERITY_ENABLE_MPI=0` in CMake (#282)
- Add `celerity::once` tag type for host tasks (equivalent to `range<0>{}`) as a replacement for `on_master_node` (#282)
- Replace `celerity::distr_queue` with `celerity::queue`, which permits multiple instances and aligns closer with SYCL (#283)
- The runtime can be explicitly shut down using `celerity::shutdown()`, complementing `celerity::init()` (#283)
- `handler::parallel_for(size_t, [size_t,] ...)` now acts as a shorthand for `parallel_for(range<1>, [id<1>,] ...)` (#288)
- Experimental support for the AdaptiveCpp generic single-pass compiler (#294)
- Constructor overloads to the `access::neighborhood` range mapper for reads in 3/5/7-point stencil codes (#292)
- The SYCL backend now uses per-device submission threads to dispatch commands for better performance.
  This new behaviour is enabled by default, and can be disabled via `CELERITY_BACKEND_DEVICE_SUBMISSION_THREADS` (#303)
- Celerity now has a thread pinning mechanism to control how threads are pinned to CPU cores.
  This can be controlled via the `CELERITY_THREAD_PINNING` environment variable (#309)

### Changed

- Update Tracy dependency to v0.11.1 (#281)
- Update libenvpp dependency to 1.5 (#312)
- Update fmt dependency to 11.1.2 (#328)
- Update spdlog dependency to HEAD > 1.15.0 (#328)
- Celerity now requires C++20 (#291)
- Automatic runtime shutdown, which was previously triggered by the last queue / buffer / host object going out of scope,
  is now postponed until process termination (`atexit()`). This allows multiple non-overlapping sections of Celerity code
  to execute in the same process (#283)
- Celerity warns on excessive calls to `queue::wait()` or `distr_queue::slow_full_sync()` in a long running program.
  This operation has a much more pronounced performance penalty than its SYCL counterpart (#283)
- On systems that do not support device-to-device copies, data is now staged in linearized buffers for better performance (#287)
- Removed the flush_async workaround for newer ACPP versions, keeping compatibility with older versions (#333)
- The `access::neighborhood` built-in range mapper now receives a `range` instead of a coordinate list (#292)
- Overhauled the [installation](docs/installation.md) and [configuration](docs/configuration.md) documentation (#309)
- Celerity will now queue up several command groups in order to combine allocations and elide resize operations.
  This behavior can be influenced using the new `experimental::set_lookahead` and `experimental::flush` APIs (#298)
- Reduced small host-buffer allocations in MPI transfers by accumulating touched boxes during `anticipate()` (#313)
- Celerity internals are no longer exposed to users through installed headers (#308)
- Buffer `access_mode` is now a dedicated `celerity::access_mode` enum instead of an alias of `sycl::access_mode`, simplifying 
  the include tree and removing namespace ambiguity. `sycl::access_mode` can no longer be used with Celerity buffers. (#315)
- Uninitialized read warnings now provide more helpful information (#321)
- Improved Tracy integration for executor starvation. Celerity now also prints a warning when execution time exceeds a 
  given percentage threshold, indicating that the application might be scheduler-bound (#322)

### Fixed

- Host-initialized buffers will not read from user-provided memory after the last reference to the buffer has been dropped (#283)
- Fix a build issue on macOS where moving a std::function did not clear the source, causing failing test cases (#285)
- Fix a path hint for finding AdaptiveCpp when using an installed Celerity (#286)
- Fix a race condition in unit tests by updating last_epoch_reached before signalling the epoch promise, ensuring proper synchronization (#307)
- Fix a build issue with (rare) configurations which enable both Tracy and OOB-checks (#331)

### Deprecated

- `celerity::distr_queue` is deprecated in favor of `celerity::queue` (#283)
- The coordinate-list constructors of `access::neighborhood` are deprecated in favor of the `range` overload (#292)

### Internal

- Command graphs generate a single "fat" push command instead of a septate push for each write and target node. (#290)
- Event polling now only happens for instructions that are actively executing (#293)
- Task management now uses epoch-based structures, removes the ring buffer size limit, and handles tasks via 
  stable pointers, simplifying scheduler and application thread interactions (#295)
- Command graph now uses `command` instead of `abstract_command`, moves CDAG-related pruning to the scheduler, 
  and maintains command pointers in the CDAG generator (#297)
- `buffer_access_map` now works in terms of consumed and produced regions instead of access modes. 
  This includes various related improvements to task requirements, execution ranges, and graph printing (#300)
- Use `region_map::update_box` instead of `update_region` where applicable (#302)
- Improved "system" benchmarks to better capture effects that are highly significant in real-world workloads (#304)
- Unified thread code, with a single source of truth for thread names and Tracy thread ordering (#310)
- Optimize `perform_task_buffer_accesses` to skip redundant last-writers updates and transpose loops, 
  yielding minor performance improvements in scheduler-bound workloads (#317)
- The SimSYCL workaround for thread safety has been removed (#318)
- Prevent unbounded growth in `receive_arbiter` by caching active transfers (#319)
- Centralize definition of Tracy colors (#320)
- Change split functions to work on box instead of chunk (#323)
- Align await-pushes with pushes by computing the union of regions for remote chunks executed on the same node (#324)
- Celerity now uses `SYCL_IS_*` macros instead of `defined(__SYCL_COMPILER_VERSION)` for checking the SYCL version (#329)
- Removed internal branches on `CELERITY_FEATURE_UNNAMED_KERNELS`, which now only exists for backwards compatibility in 
  applications (#329)


## [0.6.0] - 2024-08-12

This release includes changes that may require adjustments when upgrading:
- A single Celerity process can now manage multiple devices.
  This means that on a cluster with 4 GPUs per node, only a single MPI rank needs to be spawned per node.
- The previous behavior of having a separate process per device is still supported but discouraged, as it incurs additional overhead.
- It is no longer possible to assign a device to a Celerity process using the `CELERITY_DEVICES` environment variable.
  Please use vendor-specific mechanisms (such as `CUDA_VISIBLE_DEVICES`) for limiting the set of visible devices instead.
- We recommend performing a clean build when updating Celerity so that updated submodule dependencies are properly propagated.

We recommend using the following SYCL versions with this release:

- DPC++: 89327e0a or newer
- AdaptiveCpp (formerly hipSYCL): v24.06
- SimSYCL: master

See our [platform support guide](docs/platform-support.md) for a complete list of all officially supported configurations.

### Added

- Add support for SimSYCL as a SYCL implementation (#238)
- Extend compiler support to GCC (optionally with sanitizers) and C++20 code bases (#238)
- `celerity::hints::oversubscribe` can be passed to a command group to increase split granularity and improve computation-communication overlap (#249)
- Reductions are now unconditionally supported on all SYCL implementations (#265)
- Add support for profiling with [Tracy](https://github.com/wolfpld/tracy), via `CELERITY_TRACY_SUPPORT` and environment variable `CELERITY_TRACY` (#267)
- The active SYCL implementation can now be queried via `CELERITY_SYCL_IS_*` macros (#277)

### Changed

- All low-level host / device operations such as memory allocations, copies, and kernel launches are now represented in the single Instruction Graph for improved asynchronicity (#249)
- Celerity can now maintain multiple disjoint backing allocations per buffer, so disjoint accesses to the same buffer do not trigger bounding-box allocations (#249)
- The previous implicit size limit of 128 GiB on buffer transfers is lifted (#249, #252)
- Celerity now manages multiple devices per node / MPI rank. This significantly reduces overhead in multi-GPU setups (#265)
- Runtime lifetime is extended until destruction of the last queue, buffer, or host object (#265)
- Host object instances are now destroyed from a runtime background thread instead of the application thread (#265)
- Collective host tasks in the same collective group continue to execute on the same communicator, but not necessarily on the same background thread anymore (#265)
- Updated the internal [libenvpp](https://github.com/ph3at/libenvpp) dependency to 1.4.1 and use its new features (#271)
- Celerity's compile-time feature flags and options are now written to `version.h` instead of being passed on the command line (#277)

### Fixed

- Scheduler tracking structures are now garbage-collected after buffers and host objects go out of scope (#246)
- The previous requirement to order accessors by access mode is lifted (#265)
- SYCL reductions to which only some Celerity nodes contribute partial results would read uninitialized data (#265)

### Removed

- Celerity does not attempt to spill device allocations to the host if resizing buffers fails due to an out-of-memory condition (#265)
- The `CELERITY_DEVICES` environment variable is removed in favor of platform-specific visibility specifiers such as `CUDA_VISIBLE_DEVICES` (#265)
- The obsolete `experimental::user_benchmarker` infrastructure has been removed (#268).

## [0.5.0] - 2023-12-21

We recommend using the following SYCL versions with this release:

- DPC++: 61e51015 or newer
- hipSYCL: d2bd9fc7 or newer

### Added

- Add new environment variable `CELERITY_PRINT_GRAPHS` to control whether task and command graphs are logged (#197, #236)
- Introduce new experimental `for_each_item` utility to iterate over a celerity range (#199)
- Add new environment variables `CELERITY_HORIZON_STEP` and `CELERITY_HORIZON_MAX_PARALLELISM` to control Horizon generation (#199)
- Add support for out-of-bounds checking for host accessors (also enabled via `CELERITY_ACCESSOR_BOUNDARY_CHECK`) (#211)
- Add new `debug::set_task_name` utility for naming tasks to aid debugging (#213)
- Add new `experimental::constrain_split` API to limit how a kernel can be split (#212)
- Add GDB pretty-printers for common Celerity types (#207)
- `distr_queue::fence` and `buffer_snapshot` are now stable, subsuming the `experimental::` APIs of the same name (#225)
- Celerity now warns at runtime when a task declares reads from uninitialized buffers or writes with overlapping ranges between nodes (#224)
- Introduce new `experimental::hint` API for providing the runtime with additional information on how to execute a task (#227)
- Introduce new `experimental::hints::split_1d` and `experimental::hints::split_2d` task hints for controlling how a task is split into chunks (#227)

### Changed

- Horizons can now also be triggered by graph breadth. This improves performance in some scenarios, and prevents programs with many independent tasks from running out of task queue space (#199)

### Fixed

- In edge cases, command graph generation would fail to generate await-push commands when re-distributing reduction results (#223)
- Command graph generation was missing an anti-dependency between push-commands of partial reduction results and the final reduction command (#223)
- Don't create multiple smaller push-commands instead of a single large one in some rare situations (#229)
- Unit tests that inspect logs contained a race that would cause spurious failures (#234)

### Internal

- Improve command graph testing infrastructure (#198)
- Overhaul internal grid region and box representation, remove AllScale dependency (#204)

## [0.4.1] - 2023-09-08

We recommend using the following SYCL versions with this release:

- DPC++: 61e51015 or newer
- hipSYCL: d2bd9fc7 or newer

See our [platform support guide](docs/platform-support.md) for a complete list of all officially supported configurations.

### Removed

- Remove outdated workarounds for unsupported SYCL versions (#200, 85b7479c)

### Fixed

- Fix the behavior of dry runs (`CELERITY_DRY_RUN_NODES`) in the presence of fences or graph horizons (#196, 069f5029)
- Compatibility with recent hipSYCL >= d2bd9fc7 (#200, b174df7d)
- Compatibility with recent versions of Intel oneAPI and Arc-series dedicated GPUs (requires deactivating mimalloc, #203, c1519624)
- Work around a [bug in DPC++](https://github.com/intel/llvm/issues/10982) that breaks selection of the non-default device (#210, 2b652f8)

## [0.4.0] - 2023-07-13

We recommend using the following SYCL versions with this release:

- DPC++: 61e51015 or newer
- hipSYCL: 24980221 or newer

See our [platform support guide](docs/platform-support.md) for a complete list of all officially supported configurations.

### Added

- Introduce new experimental `host_object` and `side_effect` APIs to express non-buffer dependencies between host tasks (#68, 7a5326a)
- Add new `CELERITY_GRAPH_PRINT_MAX_VERTS` config options (#80, d3dd722)
- Named threads for better debugging (#98, 25d769d, #131, ff5fbec)
- Add support for passing device selectors to distr_queue constructor (#113, 556b6f2)
- Add new `CELERITY_DRY_RUN_NODES` environment variable to simulate the scheduling of an application on a large number of nodes (without execution or data transfers) (#125, 299ebbf)
- Add ability to name buffers for debugging (#132, 1076522)
- Introduce experimental `fence` API for accessing buffer and host-object data from the main thread (#151, 6b803f8)
- Introduce backend system for vendor-specific code paths (#162, 750f32a)
- Add `CELERITY_USE_MIMALLOC` CMake configuration option to use the mimalloc allocator (enabled by default) (#170, 234e3d2)
- Support 0-dimensional buffers, accessors and kernels (#163, 0685d94)
- Introduce new diagnostics utility for detecting erroneous reference captures into kernel functions, as well as unused accessors (#173, ff7ed02)
- Introduce `CELERITY_ACCESSOR_BOUNDARY_CHECK` CMake option to detect out-of-bounds buffer accesses inside device kernels (enabled by default for debug builds) (#178, 2c738c8)
- Print more helpful error message when buffer allocations exceed available device memory (#179, 79f97c2)

### Changed

- Update spdlog to 1.9.2 (#80, a178828)
- Overhaul logging mechanism (#80, 1b19bfc)
- Improve graph dependency tracking performance (#100, c9dab18)
- Improve task lookup performance (#112, 5139256)
- Introduce epochs as a mechanism for in-graph synchronization (#86, 61dd07e)
- Miscellaneous performance improvements (#115, 9a099d2, #137, b0254fd, #138, 02258c0, #145, f0b53ce)
- Improve scheduler performance by reducing lock contention (#111, 4547b5f)
- Improve graph generation and printing performance (#133, 8122798)
- Use [libenvpp](https://github.com/ph3at/libenvpp) to validate all `CELERITY_*` environment variables (#158, b2ced9b)
- Use native ("USM") pointers instead of SYCL buffers for backing buffer allocations (#162, 44497b3)
- Implement `range` and `id` types instead of aliasing SYCL types (#163, 0685d94)
- Disallow in-source builds (#176, 0a96d15)
- Lift restrictions on reductions for DPC++ (#175, efff21b)
- Remove multi-pass mechanism to allow reference capture of buffers and host-objects into command group functions, in alignment with the SYCL 2020 API (#173, 0a743c7)
- Drastically improve performance of buffer data location tracking (#184, adff79e)
- Switch to distributed scheduling model (#186, 0970bff)

### Deprecated

- Passing `sycl::device` to `distr_queue` constructor (use a device selector instead) (#113, 556b6f2)
- Capturing buffers and host objects by value into command group functions (capture by reference instead) (#173, 0a743c7)
- `allow_by_ref` is no longer required to capture references into command group functions (#173, 0a743c7)

### Removed

- Removed support for ComputeCpp (discontinued) (#167, 68367dd)
- Removed deprecated `host_memory_layout` (use `buffer_allocation_window` instead) (#187, f5e6510)
- Removed deprecated kernel dimension template parameter on `one_to_one`, `fixed` and `all` range mappers (#187, 40a12a4)
- Kernels can no longer receive `sycl::item` (use `celerity::item` instead), this was already broken in 0.3.2 (#163, 67ccacc)

### Fixed

- Improve performance for buffer transfers on IBM Spectrum MPI (#114, c60527f)
- Increase size limit on individual buffer transfer operations from 2 GiB to 128 GiB (#153, 972682f)
- Fix race between creating collective groups and submitting host tasks (#152, 0a4fca5)
- Align read-accessor `operator[]` with SYCL 2020 spec by returning const-reference instead of value (#156, 5011ded)

### Internal

- Add microbenchmark suite (#100, c2853ca, #107, 51f5bc5)
- Update Catch2 to v3.3 (#102, 9a6f19d, #129, 0d1e36a, #162, 5aa33d6)
- Add all_tests unit test executable (#104, c12b052)
- Add custom CSV and Markdown reporters (#109, ba3af8b)
- Introduce automatic clang-tidy checks for CI (#128, ca94bee)

## [0.3.2] - 2022-02-17

### Added

- Add support for ComputeCpp 2.7.0 and 2.8.0 with stable and experimental compilers. (2831b2a)
- Add support for using local memory with ComputeCpp. (8e2fce4)
- Print Celerity version upon runtime startup. (0681c16)
- Print warning when too few logical cores are available. (113e688)

### Fixed

- Fix race condition around reference-capture in matmul example. (76f49c9)
- Reduce hardware requirements for maximum work-group size in tests. (008a868, f0cf3f42)
- Update Catch2 submodule to v2.13.8 as a [bugfix](https://github.com/catchorg/Catch2/issues/2178). (26ca0895)
- Do not create empty chunks when splitting tasks with a small execution range in dimension 0. (15fa9293)
- Correctly handle empty buffers and buffer requirements with empty ranges. (ad99522b)
- Suppress unhelpful deprecation warnings around `sycl::atomic` from DPC++. (39dacdf5)
- Throw when submitting compute tasks with an empty execution range instead of accepting SYCL misbehavior. (baa242ad)

## [0.3.1] - 2022-01-04

We recommend Clang >= 10.0 as the host compiler to avoid false-positive
deprecation warnings.

### Fixed

- Remove blanket-statement error message upon early buffer deallocation, which
  in many cases is now legal. (6851145)
- Properly apply horizons to collective host task order-dependencies. (4488724)
- Avoid race between horizon task generation and horizon command execution.
  (f670868)
- Fix data race in `task_manager::notify_horizon_executed` (only in debug
  builds). (f641bcb)
- Don't rely on static destruction order for `user_benchmarker`. (d1c9e51)
- Restructure `wave_sim` example to avoid host side race condition for certain
  `--sample-rate` configurations. (d226b95)
- Hard-code paths for CMake dependencies in installed Celerity config to avoid
  mismatches. (4e88657)

## [0.3.0] - 2021-11-16

We recommend using the following SYCL versions with this release:

- ComputeCpp: 2.6.0 (an earlier version of this document used to recommend
  "2.6.0 or newer")
- DPC++: 7735139 or newer
- hipSYCL: 7b00e2e or newer

### Added

- Introduce aliases or custom implementations in `::celerity` namespace for most
  supported SYCL features (e.g. `celerity::access_mode`, `celerity::item` and so
  on). (c36f55e, 44c181e, f7ca077, 2588d7e, fd58422, e706db3, 7552445)
- `CELERITY_PROFILE_KERNEL` is now also supported for hipSYCL. (0521e9e)
- Add support for unnamed kernels (hipSYCL and DPC++ only). (7a3431e)
- Add support for nd-range `parallel_for` alongside `local_accessor` (hipSYCL
  and DPC++ only) and `group` functions. (2588d7e)
- Add support for SYCL 2020-style reductions (hipSYCL with required patch, DPC++
  partially, ComputeCpp unsupported). (e79f765)
- Add support for DPC++ as a SYCL implementation. (44c181e)
- The API for accessing distributed data from within host tasks (previously
  known as `host_memory_layout`) is streamlined into a new
  `buffer_allocation_window` API. (ad66329)
- Add support for multi-dimensional subscript operators for host and device
  accessors. (c720ffb)
- Add support for SYCL 2020-style accessor constructors as well as new
  `access_mode` and `target` enums. (c36f55e)

### Changed

- Celerity will now fall back to using any available SYCL devices instead of
  aborting in case no GPUs can be found. (0d87461)
- Improve performance of some applications with large task graphs. (1417296)
- Rename `CELERITY_PROFILE_OCL` to `CELERITY_PROFILE_KERNEL`. (ae94ef4)
- Improve handling of configuration environment variables such as
  `CELERITY_DEVICES`. (fc595d2)
- Terminate execution in case an asynchronous SYCL error is reported. (10d3d75)
- Remove dependency on Boost. (ae66f22)
- Report an error when more than one build configuration (Debug, Release, ...)
  of Celerity is installed to the same location. (2c12944)

### Deprecated

- `host_memory_layout` and associated functions are being deprecated in favor of
  `buffer_allocation_window`. (ad66329)
- Range mappers no longer require kernel and buffer dimensions to be explicitly
  specified. Doing so will now trigger a deprecation warning. (50dd62d)

### Removed

- Remove support for `CELERITY_FORCE_WG` configuration environment variable.
  (afe81cc)

### Fixed

- Fix a crash occurring when creating new buffers after a number of tasks have
  already been processed. (d33c8d2)
- Forward correct offset / range to SYCL accessors internally. (349d58b)
- Fix a crash that could happen when building a Debug executable against a
  Release installation of Celerity or vice-versa. (2c12944)
- Fix a bug that could cause nested SYCL command groups to be submitted. (750b28a)

## [0.2.1] - 2020-09-09

### Fixed

- Re-enable ComputeCpp workaround for explicit copy operations. (f58b146b)
- Fix compilation on Windows by avoiding the `TRUE` literal as enum value.
  (8de922e9)
- Fix compilation with Boost < 1.67 by using backwards compatible header.
  (a51c98a7)

## [0.2.0] - 2020-09-04

### Added

- Following the release of the SYCL 2020 provisional spec, master access tasks
  have been retired in favor of host tasks. These are scheduled in command groups
  in the same fashion as compute tasks. In addition to master-only execution,
  they allow distributing host code amongst nodes. (bbf90637)
- Celerity buffers are now fully virtualized, meaning that your Celerity
  application only allocates as much memory as required on each node.
  (8a203872)
- _(Experimental)_ Collective host tasks allow integration of distributed I/O
  by providing an infrastructure to call MPI collective APIs like parallel
  HDF5 from within asynchronous Celerity tasks. (bbf90637)
- Properly support 3D kernels. (e5543bd0)

### Changed

- Celerity now uses (and requires) C++17. (5eec3e02)
- Celerity should now perform better with large command graphs. (5d876a5a)
- Celerity should now be able to automatically assign a unique compute device
  to each node on a host, given that a sufficient number of devices is
  available. (9d3da06e)

### Fixed

- Don't print an error message regarding buffer lifetime for trivial programs
  (i.e., programs containing no tasks). (ae133458)

### Removed

- Removed `celerity::queue::with_master_access`, which is replaced by the
  more powerful `celerity::handler::host_task`. (bbf90637)

## [0.1.0] - 2019-09-05

**Hello, World!** This is our first release!
