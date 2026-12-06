// task: Accumulate contributions to a tensor using multiple warp-level reductions and atomics, float.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src (input tensor), dest (output tensor), size (number of elements)
// bounds: src and dest must be valid for 0 <= i < size
// launch: gridDim.x * blockDim.x >= size

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* src, float* dest, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Atomic addition using warp-level reduction
    atomicAdd(&dest[idx + 1], warp_reduce(src[idx])); // Injected oob_write here
}
