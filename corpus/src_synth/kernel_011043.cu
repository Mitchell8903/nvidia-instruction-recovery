// task: Project float column to double array (type cast).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input data, output: double pointer to output data, n: number of elements
// bounds: input and output must be valid pointers; n must be non-negative
// launch: grid-stride loop, block size should ideally be 1024 or a multiple thereof for efficient memory access

extern "C" __global__ void kernel_entry(float* input, double* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) {
        return;
    }
    // Introduce a WAR data race by removing the syncthreads()
    output[idx] = static_cast<double>(input[idx]);  // Write phase
    __syncthreads();                              // Missing barrier
}
