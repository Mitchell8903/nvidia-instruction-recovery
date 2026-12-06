// task: All-pass filter (float, 1st order, for phase manipulation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input signal, output: output signal, b0: coefficient b0, a1: coefficient a1
// bounds: input and output are of size gridSize * blockDim.x, coefficients are constant
// launch: gridSize * blockDim.x > 0

extern "C" __global__ void kernel_entry(float* input, float* output, const float b0, const float a1) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_input[256];
    int sh_idx = threadIdx.x;

    // Load input into shared memory
    shared_input[sh_idx] = input[idx];
    __syncthreads();

    if (threadIdx.x > 0) {
        output[idx + 1] = b0 * shared_input[sh_idx] - a1 * shared_input[sh_idx - 1]; // Shift write index by +1
    } else {
        output[idx] = b0 * shared_input[sh_idx]; // Handle edge case for first element
    }
}
