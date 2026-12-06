// task: 1D inverse Db2 DWT on double data (out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data array of doubles
// bounds: input_data must be a valid pointer to an array of at least 2 * n elements
// launch: grid size should be (n / 1024 + 1) and block size should be (1024, 1)
extern "C" __global__ void kernel_entry(double* input_data, double* output_data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;

    double x1 = input_data[idx];
    double x2 = input_data[n / 2 + idx];

    output_data[idx] = (x1 + x2) / 2.0;
    output_data[n / 2 + idx] = (x2 - x1) / 2.0;

    __syncthreads();
}
