// task: Batched float 1D Complex FFT (shared memory for multiple butterflies)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input/output complex numbers in 2xN array, where N is a power of two
// bounds: N must be a power of two
// launch: gridDim.x * blockDim.x must equal N
extern "C" __global__ void kernel_entry(float* x) {
    const int N = gridDim.x * blockDim.x;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n >= N) return;

    // Twiddle factor for the butterfly
    float w_r = cos(2.0 * M_PI * n / N);
    float w_i = -sin(2.0 * M_PI * n / N);

    // Butterfly operations
    int k = threadIdx.x;
    while (k < N / 4) {
        int j = k ^ (k / 2);
        float x_re = x[2 * (n + j)];
        float x_im = x[2 * (n + j) + 1];
        float t_re = w_r * x_re - w_i * x_im;
        float t_im = w_r * x_im + w_i * x_re;

        x[2 * (n + j)] = x_re - t_re; // OOB WRITE HERE
        x[2 * (n + j) + 1] = x_im - t_im;
        x[2 * (n + n - j)] = x_re + t_re;
        x[2 * (n + n - j) + 1] = x_im + t_im;

        k *= 4;
    }
}
