// task: Compute 1D real-valued double FFT using packed storage and optimized kernel
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void butterfly(double *data, int N, int stride) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N / 2) return;

    double angle = -2.0 * M_PI * idx / N;
    double t1 = cos(angle);
    double t2 = sin(angle);

    double real = data[idx * stride] + data[(N / 2 + idx) * stride] * t1;
    double imag = data[idx * stride + 1] + data[(N / 2 + idx) * stride + 1] * t2;

    data[idx * stride] = real - imag;
    data[idx * stride + 1] = real + imag;

    real = data[(idx + N / 4) * stride] - data[(N / 2 + idx + N / 4) * stride] * t1;
    imag = data[(idx + N / 4) * stride + 1] + data[(N / 2 + idx + N / 4) * stride + 1] * t2;

    data[(idx + N / 4) * stride] = real + imag;
    data[(idx + N / 4) * stride + 1] = imag - real;
}

extern "C" __global__ void kernel_entry(double *data, int N, int logN, double *twiddle) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= N) return;

    // Unpack complex number from packed storage
    double real = data[idx];
    double imag = data[N + idx];

    // Apply twiddle factors
    for (int s = 0; s < logN; ++s) {
        int stride = 1 << s;
        if (threadIdx.x % 2 == 0) { // Introduce divergence here
            __syncthreads();
        }
        double angle = -2.0 * M_PI * idx / N * stride;
        double t1 = cos(angle);
        double t2 = sin(angle);

        real += data[(idx + stride) * N + idx] * t1 - data[(idx + stride) * N + idx + 1] * t2;
        imag += data[(idx + stride) * N + idx] * t2 + data[(idx + stride) * N + idx + 1] * t1;
    }

    // Pack complex number back into storage
    data[idx] = real;
    data[N + idx] = imag;
}
