// task: Evaluate float fitness per warp, summing results to global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: input fitness values, out: output fitness sums
// bounds: f is a 4096-element array, out is a single element
// launch: 1 block of 32 threads

extern "C" __global__ void kernel_entry(float* f, float* out) {
    const int idx = threadIdx.x;
    extern __shared__ float shared[];

    if (idx < 4096) {
        shared[idx] = f[idx];
    } else {
        shared[idx] = 0.0f; // Initialize for bounds outside
    }
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (idx < s) {
            shared[idx] += shared[idx + s];
        }
        __syncthreads();
    }

    if (idx == 0) {
        out[0] = shared[0];
    }
}
