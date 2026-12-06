// task: 1D forward Haar DWT for even-indexed coefficients (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in [input array], out [output array], N [size of arrays]
// bounds: N is power of 2
// launch: 1D grid, N/2 blocks, each block processes two elements

__device__ float avg(float a, float b) {
    return (a + b) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * 2 >= N) return;

    // Injected oob_read vulnerability
    float a = in[idx * 2 + 1];  // Shift read index by +1
    float b = in[idx * 2 + 1];

    out[idx] = avg(a, b);
}
