// task: Compute 1D batched C2R float IFFT (Cooley-Tukey)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x[] - input complex numbers (batched 1D array)
// bounds: N is power of 2, batch_size is positive integer
// launch: gridDim.x = batch_size, blockDim.x = N

__device__ float real_part(float a, float b) {
    return a;
}

__device__ float imag_part(float a, float b) {
    return -b;
}

extern "C" __global__ void kernel_entry(float* x, int N, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * batch_size) {
        return;
    }

    long long i = idx % N;
    long long j = 0;
    for (; j < N; j += 2) {
        float t_real = x[idx] * real_part(cos(j * M_PI / N), sin(j * M_PI / N));
        float t_imag = x[idx] * imag_part(cos(j * M_PI / N), sin(j * M_PI / N));
        if (threadIdx.x < N/2) {
            __syncthreads();
        }
        x[idx] = t_real + t_imag;
        idx += N;
    }
}
