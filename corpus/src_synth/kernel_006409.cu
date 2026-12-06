// task: Perform a single iteration of a multigrid solver (float, restriction or prolongation step)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input data, dst: output data, n: size of the array
// bounds: 0 <= i < n
// launch: grid stride loop, block size should be a multiple of 2
extern "C" __global__ void kernel_entry(float* src, float* dst, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform restriction or prolongation step
    dst[idx] = (src[2 * idx] + src[2 * idx + 1]) / 2.0f; // Out-of-bounds write here
}
