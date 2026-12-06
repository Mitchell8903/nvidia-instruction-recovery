// task: Generate 3D IFFT float2 twiddle factors for plane passes
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N: size of the FFT (assumed to be a power of 2)
// bounds: N > 0, N is a power of 2
// launch: (N/16) x (N/16) x 1 blocks, (16) x (16) x 1 threads per block

__device__ float2 twiddle(float angle) {
    return make_float2(cosf(angle), sinf(angle));
}

extern "C" __global__ void kernel_entry(int N, float2* twiddles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= N || idy >= N) return;

    int i = idy * N + idx;
    float angle = -2.0f * M_PI * (i / 4.0f); // Plane pass
    if (threadIdx.x % 2 == 0) {
        twiddles[i] = twiddle(angle);
    } else {
        __syncthreads();
    }
}
