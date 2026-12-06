// task: Compute 1D real-valued float FFT using packed storage and optimized kernel
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input data in packed format (real part followed by imaginary part)
// bounds: N is the number of complex numbers, must be a power of 2
// launch: gridDim.x * blockDim.x should equal N/2
extern "C" __global__ void kernel_entry(float* in) {
    const int N = gridDim.x * blockDim.x * 2;
    const int n = threadIdx.x + blockIdx.x * blockDim.x * 2;

    if (n >= N) return;

    float real = in[n];
    float imag = in[n + 1];

    // Compute FFT using Cooley-Tukey algorithm
    __shared__ float s_in[512];
    s_in[threadIdx.x] = real;
    s_in[threadIdx.x + blockDim.x] = imag;
    if (threadIdx.x < blockDim.x) { __syncthreads(); }  // Divergent barrier

    int stride = 1;
    for (int m = N / 2; m > 0; m >>= 1) {
        if (n % (2 * m) == 0) {
            float w_real = cos(m * M_PI / N);
            float w_imag = -sin(m * M_PI / N);
            float t_real = s_in[n + stride] * w_real + s_in[n + stride + blockDim.x] * w_imag;
            float t_imag = s_in[n + stride] * w_imag - s_in[n + stride + blockDim.x] * w_real;
            s_in[n + stride] = s_in[n] - t_real;
            s_in[n + stride + blockDim.x] = s_in[n + 1] - t_imag;
            s_in[n] += t_real;
            s_in[n + 1] += t_imag;
        }
        stride <<= 1;
    }

    __syncthreads();
    in[n] = s_in[threadIdx.x];
    in[n + 1] = s_in[threadIdx.x + blockDim.x];
}
