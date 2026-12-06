// task: Compute 1D batched C2R float IFFT with dynamic batch size
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: Input complex array in interleaved format (real, imag), n: Batch size, N: FFT size
// bounds: 0 <= i < n * N, 0 <= j < N
// launch: dynamic grid and block sizes

__device__ void c2r_ifft(float* data, int n, int N) {
    // Initialize shared memory for the input data
    __shared__ float s_data[512];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * N) {
        s_data[threadIdx.x] = data[idx];
    }
    __syncthreads();

    // Perform IFFT using a simple Cooley-Tukey algorithm
    for (int m = 1; m < N; m *= 2) {
        int half_m = m / 2;
        #pragma unroll
        for (int k = 0; k < half_m; ++k) {
            int even_idx = idx * 2 * k;
            int odd_idx = even_idx + m;

            float real_even = s_data[even_idx];
            float imag_even = 0.0f;
            float real_odd = s_data[odd_idx];
            float imag_odd = 0.0f;

            if (idx < n) {
                real_odd *= -1.0f; // Conjugate odd part for IFFT
            }

            float cos_val = __cosf(2 * M_PI * k / N);
            float sin_val = __sinf(2 * M_PI * k / N);

            s_data[even_idx] = real_even + cos_val * real_odd - sin_val * imag_odd; // WAW race
            s_data[odd_idx] = imag_even + cos_val * imag_odd + sin_val * real_odd; // WAW race
        }
        __syncthreads();
    }

    if (idx < n * N) {
        data[idx] = s_data[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* data, int n, int N) {
    c2r_ifft(data + blockIdx.x * n * N, n, N);
}
