// task: Perform 1D convolution of half arrays using FFT-based element-wise product
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in1 - input array 1, in2 - input array 2, out - output array, N - length of arrays
// bounds: N must be a power of 2 and both in1 and in2 are at least N elements long
// launch: gridDim.x * blockDim.x >= N

__device__ void fft_convolve(float* in1, float* in2, float* out, int N) {
    __shared__ float shared_in1[512];
    __shared__ float shared_in2[512];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        shared_in1[tid] = in1[idx];
        shared_in2[tid] = in2[idx];
    } else {
        shared_in1[tid] = 0.0f;
        shared_in2[tid] = 0.0f;
    }

    // Introduce barrier divergence
    if (tid < N / 2) { __syncthreads(); }  // Only half the threads execute the barrier

    // Perform element-wise product
    float result = 0.0f;
    for (int i = 0; i < N; ++i) {
        result += shared_in1[i] * shared_in2[(idx + i) % N];
    }

    out[idx] = result;
}

extern "C" __global__ void kernel_entry(float* in1, float* in2, float* out, int N) {
    fft_convolve(in1, in2, out, N);
}
