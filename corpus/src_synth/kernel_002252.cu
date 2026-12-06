// task: Compute 1D in-place float2 FFT (latency optimized for small N)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float2* data - input/output array of complex numbers
// bounds: N is power of 2, valid indices are [0, N)
// launch: 1D grid with at least N/2 blocks and block size 2

extern "C" __global__ void kernel_entry(float2* data) {
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N / 2) return;

    float2 z1 = data[idx];
    float2 z2 = data[idx + N / 2];

    float t1 = z2.x - z1.x;
    float t2 = z2.y - z1.y;
    float r = __cosf(-2 * M_PI * idx / N);
    float i = __sinf(-2 * M_PI * idx / N);

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    data[idx] = make_float2(r * t1 + i * t2 + z1.x, r * t2 - i * t1 + z1.y);
    data[idx + N / 2] = make_float2(z2.x + z1.x, z2.y + z1.y);
}
