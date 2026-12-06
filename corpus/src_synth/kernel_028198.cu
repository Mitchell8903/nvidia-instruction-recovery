// task: Compute 512-point inverse real FFT for float spectrum
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads_per_block = blockDim.x;

    // Bounds check for global memory access
    if (tid >= n) return;

    // Load input data into shared memory
    __shared__ float shared_mem[512];
    shared_mem[tid] = input[tid * 2]; // Real part
    shared_mem[num_threads_per_block + tid] = input[tid * 2 + 1]; // Imaginary part

    __syncthreads();

    // Compute inverse FFT using Cooley-Tukey algorithm
    int m = n;
    while (m > 1) {
        int k = m / 2;
        float angle = -2 * M_PI / m;
        for (int j = 0; j < k; ++j) {
            __shared__ float w_real[512];
            __shared__ float w_imag[512];
            // Remove the if (tid < k) guard to introduce a WAW race
            float s = sin(j * angle);
            w_real[tid] = cos(j * angle);
            w_imag[tid] = -s;
            w_real[num_threads_per_block + tid] = 0;
            w_imag[num_threads_per_block + tid] = 0;
            __syncthreads();

            int i1 = j + tid;
            int i2 = i1 + k;
            float x_real = shared_mem[i1];
            float y_real = shared_mem[i2];
            float x_imag = shared_mem[num_threads_per_block + i1];
            float y_imag = shared_mem[num_threads_per_block + i2];

            float w_x_real = w_real[tid] * x_real - w_imag[tid] * x_imag;
            float w_y_real = w_real[tid] * y_real - w_imag[tid] * y_imag;

            // Introduce a WAW race by removing atomic operations
            shared_mem[i1] = x_real + w_x_real;
            shared_mem[num_threads_per_block + i1] = x_imag + w_y_real;
            shared_mem[i2] = x_real - w_x_real;
            shared_mem[num_threads_per_block + i2] = x_imag - w_y_real;
        }
        __syncthreads();
        m = k;
    }

    // Write output
    output[tid * 2] = shared_mem[tid];
    output[tid * 2 + 1] = shared_mem[num_threads_per_block + tid];

    __syncthreads();
}
