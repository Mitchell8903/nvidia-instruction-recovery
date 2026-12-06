// task: Compute 13 MFCCs with double precision for DCT (float input)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double dct(double x, int k) {
    static const double pi = 3.14159265358979323846;
    return (k == 0 ? sqrt(1.0 / 16.0) : sqrt(2.0 / 16.0)) * cos(pi * k * (2.0 * blockIdx.x + 1.0) * x / 16.0);
}

extern "C" __global__ void kernel_entry(float* input, double* output, int num_samples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        double sum = 0.0;
        for (int k = 0; k < 13; ++k) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
            sum += dct(input[idx], k);
        }
        output[idx] = sum;
    }
}
