// task: Compute 1D R2C double FFT (Cooley-Tukey)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define PI 3.14159265358979323846

__device__ void complexMultiply(double real1, double imag1, double real2, double imag2, double *resultReal, double *resultImag) {
    *resultReal = real1 * real2 - imag1 * imag2;
    *resultImag = real1 * imag2 + imag1 * real2;
}

__device__ void complexAdd(double real1, double imag1, double real2, double imag2, double *resultReal, double *resultImag) {
    *resultReal = real1 + real2;
    *resultImag = imag1 + imag2;
}

extern "C" __global__ void kernel_entry(const double *inputReal, const double *inputImag, double *outputReal, double *outputImag, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    double real = inputReal[idx];
    double imag = inputImag[idx];

    // Perform the forward FFT
    for (int s = 1; s < N; s *= 2) {
        int m = N / (2 * s);
        __syncthreads();
        for (int j = 0; j < s; ++j) {
            double angle = -2.0 * PI * j / (2 * s);
            double cosVal = cos(angle);
            double sinVal = sin(angle);

            int k = idx % (2 * s);
            if (k < s) {
                complexMultiply(real, imag, cosVal, -sinVal, &real, &imag); // Removed __syncthreads()
            } else {
                complexMultiply(inputReal[idx], inputImag[idx], cosVal, -sinVal, &outputReal[k - s], &outputImag[k - s]); // Removed __syncthreads()
            }
        }
    }

    outputReal[idx] = real;
    outputImag[idx] = imag;
}
