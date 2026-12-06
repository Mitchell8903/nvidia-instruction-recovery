// task: Apply 1D FIR filter with shared memory for coefficients, single precision
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, float *coefficients, int input_size, int filter_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size - filter_size + 1) return;

    extern __shared__ float s_coefficients[];
    for (int i = 0; i < filter_size; ++i) {
        s_coefficients[i] = coefficients[i];
    }
    __syncthreads();

    output[idx] = input[idx]; // WAW data race: multiple threads write to the same address
}
