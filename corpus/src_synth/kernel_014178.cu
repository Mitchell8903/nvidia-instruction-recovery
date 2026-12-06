// task: 1D inverse Haar DWT level 2 reconstruction (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in[0..n-1]: input array of n floats, n must be a power of 2
// bounds: n must be >= 4 and a power of 2
// launch: threadsPerBlock=32, blocksPerGrid=(n+31)/32

__device__ float interpolate(float a, float b, float c) {
    return (a + c) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Inverse Haar DWT level 2
    const int half_n = n / 2;
    if (idx < half_n) {
        out[idx] = in[2 * idx] - interpolate(in[2 * idx], in[2 * idx + 1], in[2 * idx + 2]);
    } else {
        out[idx] = in[2 * idx - n + 1] + interpolate(in[2 * idx - n + 1], in[2 * idx - n + 2], in[2 * idx - n + 3]);
    }
}
