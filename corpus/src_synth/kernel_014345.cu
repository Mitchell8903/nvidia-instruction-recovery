// task: Continuous Wavelet Transform (CWT) convolution with Morlet wavelet (1D, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double morlet(double x, double s) {
    const double pi = 3.141592653589793;
    return exp(-0.5 * pow(x / s, 2)) * cos(2 * pi * x / s);
}

extern "C" __global__ void kernel_entry(double* x, const double* scales, double* cwt_out, int Nx, int M) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Nx) return;

    for (int m = 0; m < M; ++m) {
        const double scale = scales[m];
        double sum = 0.0;
        for (long long j = 0; j < Nx; ++j) {
            double diff = i - j;
            sum += x[j] * morlet(diff, scale);
        }
        cwt_out[i + m * Nx] = sum; // Removed __syncthreads()
    }
}
