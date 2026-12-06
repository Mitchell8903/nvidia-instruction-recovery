// task: Dose calculation, float, Monte Carlo step for electron transport, shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: position in 3D space, v: velocity vector, s: shared memory for intermediate results
// bounds: x and v are within valid ranges, s is pre-allocated with enough space per block
// launch: grid-stride loop, each thread calculates a single dose contribution

__device__ float calculate_dose(float x, float v) {
    // Simplified dose calculation (replace with actual formula)
    return x * v;
}

extern "C" __global__ void kernel_entry(float* x, float* v, float* s, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Shared memory access bounds check
    if (tid < blockDim.x) {
        s[tid] = calculate_dose(x[tid], v[tid]);
        __syncthreads();
    }

    // Grid-stride loop to handle more elements than can fit in shared memory
    for (int stride = blockDim.x; stride < n; stride *= 2) {
        if ((tid + stride) < n) {
            s[tid] += calculate_dose(x[tid + stride], v[tid + stride]);
            __syncthreads();
        }
    }

    // Write result back to global memory
    x[tid + 1] = s[tid];  // Out-of-bounds write
}
