// task: Compute 1D batched R2C float FFT with zero-padding to a specific length
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   batch_size (int): Number of complex vectors in the batch
//         input_size (int): Length of each input vector before padding
//         output_size (int): Total length of each vector after zero-padding
//         input_data (float*): Input data, 2 * batch_size * input_size floats
//         output_data (float*): Output data, 2 * batch_size * output_size floats
// bounds: batch_size > 0, input_size > 0, output_size >= input_size
// launch: gridDim.x = (batch_size + 31) / 32; blockDim.x = 32

__device__ float sin_pi_over_n(long long n, long long k) {
    if (k == 0 || k == n - 1) return 0.0f;
    return __sinf((float)(k * M_PI) / n);
}

__device__ float cos_pi_over_n(long long n, long long k) {
    if (k == 0 || k == n - 1) return 1.0f;
    return __cosf((float)(k * M_PI) / n);
}

extern "C" __global__ void kernel_entry(int batch_size, int input_size, int output_size, const float* input_data, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_size) return;

    long long b = idx / output_size;
    long long n = 2 * output_size;
    long long k = idx % output_size;
    float real = 0.0f, imag = 0.0f;

    for (long long j = 0; j < input_size; ++j) {
        long long i = 2 * j;
        if (threadIdx.x < input_size) { __syncthreads(); } // Introduce barrier divergence
        real += input_data[b * n + i] * cos_pi_over_n(n, k * j);
        imag -= input_data[b * n + i] * sin_pi_over_n(n, k * j);
    }

    output_data[b * n + 2 * k] = real;
    output_data[b * n + 2 * k + 1] = imag;
}
