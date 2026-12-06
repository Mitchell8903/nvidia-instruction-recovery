// task: Compute 20 MFCCs with double precision for DCT (half input)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 20) return;

    double sum = 0.0;
    for (int k = 0; k < 10; ++k) {
        sum += cos(M_PI * idx * (2 * k + 1) / 40.0) * input[k];
    }
    output[idx] = sum; // Removed __syncthreads()
}
