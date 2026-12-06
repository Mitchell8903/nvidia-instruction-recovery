// task: 1D inverse Db4 DWT on double data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* input, double* output,
    int size) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size || size % 4 != 0) return;

    // Compute the coefficients
    double a1 = (input[idx] + input[idx + 2]) / sqrt(2.0);
    double b1 = (input[idx] - input[idx + 2]) / sqrt(2.0);
    double a2 = (input[idx + 1] + input[idx + 3]) / sqrt(2.0);
    double b2 = (input[idx + 1] - input[idx + 3]) / sqrt(2.0);

    // Remove the synchronization barrier
    // __syncthreads();

    // Compute the output
    output[idx * 4] = a1 + a2;
    output[idx * 4 + 1] = b1 + b2;
    output[idx * 4 + 2] = a1 - a2;
    output[idx * 4 + 3] = b1 - b2;
}
