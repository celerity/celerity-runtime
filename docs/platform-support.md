---
id: platform-support
title: Officially Supported Platforms
sidebar_label: Platform Support
---

The most recent version of Celerity aims to support the following environments.

## SYCL Implementations

* AdaptiveCpp (formerly hipSYCL) ≥ revision [`v24.06.0`](https://github.com/AdaptiveCpp/AdaptiveCpp/tree/v24.06.0), with
  * CUDA ≥ 11.0
  * Clang ≥ 14.0 for CUDA &lt; 12.0, Clang ≥ 16.0 for CUDA ≥ 12.0
  * on NVIDIA hardware with compute capability ≥ 7.0 (`-DACPP_TARGETS=cuda:*`)
  * or on CPUs via OpenMP (`-DACPP_TARGETS=omp`, implicit)
  * any target with the `generic` SSCP compiler (experimental, `-DACPP_TARGETS=generic`, which is the default)
* DPC++ ≥ revision [`ad494e9d`](https://github.com/intel/llvm/tree/ad494e9d)
  * [Intel Compute Runtime](https://github.com/intel/compute-runtime) ≥ 24.13.29138.7
  * [oneAPI Level Zero](https://github.com/oneapi-src/level-zero) ≥ 1.17.0
  * on integrated and dedicated Intel GPUs
* SimSYCL [HEAD](https://github.com/celerity/SimSYCL)

Other hardware or backend configurations might work, but have not been tested or verified.

ComputeCpp is no longer supported since its discontinuation.

### Intel Arc A770 GPUs with Level Zero

When two GPUs concurrently copy data to disjoint parts of the same host cache line, some values can remain
stale even after both copies have completed. For example, a buffer fence that collects data from multiple devices can
return an incorrect snapshot. We reproduced this with regular command lists in a standalone Level Zero
program using two Intel Arc A770s, Intel Compute Runtime 24.13.29138.7 and Level Zero 1.17.0.

Our DPC++ CI jobs set `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` to work around this issue. Immediate command
lists submit operations without batching, which can affect performance.

On the same system with [DPC++ `44c58bb0`](https://github.com/intel/llvm/tree/44c58bb0c5e9bf2ff3c2b47b123672fc67b4697f),
copies of 500 floats per row into a 1,000-column host buffer can still leave stale values, even with one GPU.
This also affected the distributed I/O example. For this compiler revision CI additionally sets
`UR_L0_USE_COPY_ENGINE_FOR_D2D_COPY=1`. Despite the name, this [adapter revision](https://github.com/oneapi-src/unified-runtime/blob/7eae5c80a9e969bc12fda57c9cc0a0970f0cd17f/source/adapters/level_zero/memory.cpp#L62-L79)
also consults the setting for device-to-host copies. The failures did not recur with the copy engine.

On affected systems, set the relevant environment variables before launching the application. Celerity
leaves the choice of command list type and engine to the SYCL implementation.

## MPI Implementations

Even though we primarily test with OpenMPI, Celerity should be compatible with any MPI 2 implementation.

> Note that the latest version of Celerity breaks with OpenMPI < 4.0.2 due to
> [a known bug around `mpi_assert_allow_overtaking`](https://docs.open-mpi.org/en/main/release-notes/changelog/v4.0.x.html#open-mpi-version-4-0-2).
> Make sure to upgrade your version of OpenMPI if you're currently running 4.0.1 or older.

## Continuously Tested Configurations

We automatically verify Celerity's build process and test suites against a select number of system configurations.

Those are (CRT = Intel Compute Runtime, L0 = oneAPI Level Zero):

| SYCL        | SYCL version                                                                                       | OS           | GPU             | Build type     |
|-------------|----------------------------------------------------------------------------------------------------|--------------|-----------------|----------------|
| DPC++       | [`ad494e9d`](https://github.com/intel/llvm/tree/ad494e9d) (CRT 24.13.29138.7, L0 1.17.0)           | Ubuntu 22.04 | Intel Arc A770  | Debug, Release |
| DPC++       | [`HEAD`](https://github.com/intel/llvm/) (CRT 24.13.29138.7, L0 1.17.0)                            | Ubuntu 24.04 | Intel Arc A770  | Debug, Release |
| AdaptiveCpp | [`v24.06.0`](https://github.com/AdaptiveCpp/AdaptiveCpp/tree/v24.06.0) (Clang 14.0, CUDA 11.8.0)   | Ubuntu 22.04 | NVIDIA RTX 2070 | Debug, Release |
| AdaptiveCpp | [`HEAD`](https://github.com/AdaptiveCpp/AdaptiveCpp) (Clang 18.0, CUDA 12.5.0)\*                   | Ubuntu 24.04 | NVIDIA RTX 2070 | Debug, Release |
| SimSYCL     | [`HEAD`](https://github.com/celerity/SimSYCL) (GCC 13.2)                                           | Ubuntu 24.04 | (None)          | Debug, Release |
| SimSYCL     | [`HEAD`](https://github.com/celerity/SimSYCL) (Clang 22.1.3 bundled with Visual Studio)            | Windows      | (None)          | Debug, Release |

\* currently requires a patch for an illegal macro definition in CUDA:

```diff
--- a/include/crt/host_defines.h	2023-04-03 14:40:16.471254404 +0200
+++ b/include/crt/host_defines.h	2023-03-23 22:07:22.000000000 +0100
@@ -70,7 +70,7 @@
 #define __no_return__ \
         __attribute__((noreturn))
         
-#if defined(__CUDACC__) || defined(__CUDA_ARCH__) || defined(__CUDA_LIBDEVICE__)
+#if (defined(__CUDACC__) || defined(__CUDA_ARCH__) || defined(__CUDA_LIBDEVICE__)) && !defined(__clang__)
 /* gcc allows users to define attributes with underscores, 
    e.g., __attribute__((__noinline__)).
    Consider a non-CUDA source file (e.g. .cpp) that has the 

```
