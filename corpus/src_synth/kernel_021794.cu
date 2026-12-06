// task: Update global best for float PSO with `atomicCAS` for comparison and swap.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   f: fitness value to update, b: current global best, g: grid stride, x: thread index
// bounds: 0 <= x < blockDim.x * gridDim.x, 0 <= f, b
// launch: 1D grid, 1D block

__device__ float atomic_min(float* address, float value) {
    int *address_as_i = (int*)address;
    int assumed;
    do {
        assumed = *address_as_i;
        if (__int_as_float(assumed) <= value)
            break;
    } while (!atomicCAS(address_as_i, assumed, __float_as_int(value)));
    return __int_as_float(assumed);
}

extern "C" __global__ void kernel_entry(float* f, float* b, int g, int x) {
    long long idx = (long long)x * g;
    if (idx < 0 || idx >= blockDim.x * gridDim.x)
        return;

    // Remove the synchronization barrier
    atomic_min(b, f[idx]);
}
