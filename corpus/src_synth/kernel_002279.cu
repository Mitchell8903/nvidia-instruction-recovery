// task: Calculate cross-power spectrum for two 1D float2 FFT outputs
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2* fft_out_1, float2* fft_out_2, float2* result, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Bounds check for shared memory
    __shared__ float2 s_fft_out_1[32];
    __shared__ float2 s_fft_out_2[32];

    int tid = threadIdx.x % 32;
    if (threadIdx.x < N) {
        s_fft_out_1[tid] = fft_out_1[i];
        s_fft_out_2[tid] = fft_out_2[i];
    }
    __syncthreads();

    // Bounds check for global memory access
    float real_part = 0.0f;
    float imag_part = 0.0f;

    // Remove the if (i < N) guard to introduce a WAW race
    real_part = s_fft_out_1[tid].x * s_fft_out_2[tid].x - s_fft_out_1[tid].y * s_fft_out_2[tid].y;
    imag_part = s_fft_out_1[tid].x * s_fft_out_2[tid].y + s_fft_out_1[tid].y * s_fft_out_2[tid].x;

    __syncthreads();

    if (threadIdx.x < N) {
        result[i] = make_float2(real_part, imag_part);
    }
}
