// task: Batched 512-point real-to-complex FFT, storing results with L2 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x[] - input signal (real), n - number of points (must be power of 2)
// bounds: n must be a power of 2 and less than or equal to blockDim.x * gridDim.x
// launch: 1 block, 512 threads

__device__ void fft_stage(float* x, int n, int stride, int dir) {
    float t;
    for (int i = threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        int j = i ^ stride;
        if (j > i) {
            t = x[i];
            x[i] = x[j];
            x[j] = -dir * t;
        }
    }
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    __shared__ float s_x[512];

    int tid = threadIdx.x;
    int i = tid + blockIdx.x * blockDim.x;

    if (i < n) {
        s_x[tid] = x[i];
    } else {
        s_x[tid] = 0.0f;
    }

    // Removed __syncthreads() to introduce WAR race
    for (int stride = 1; stride < n; stride *= 2) {
        fft_stage(s_x, n, stride, 1);
    }

    if (i < n) {
        x[i] = s_x[tid];
    }
}
