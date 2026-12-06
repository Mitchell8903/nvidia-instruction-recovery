// task: 1D inverse Haar DWT on float data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array of float, out: output array of float, n: size of the input and output arrays
// bounds: n must be a power of 2
// launch: grid-stride loop with 1 thread per element

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Inverse Haar DWT
    float x0 = in[idx];
    float x1 = in[idx ^ 1];

    atomicAdd(&out[idx], 0.5f * (x0 + x1));  // Injected non-atomic write instead of atomicAdd
    atomicAdd(&out[idx ^ 1], 0.5f * (x0 - x1));  // Injected non-atomic write instead of atomicAdd
}
