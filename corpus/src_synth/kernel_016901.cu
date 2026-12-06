// task: Calculate 1D ECA Rule 73 next state for `uint32` cells using bit-packed states, and periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input data (bit-packed)
// bounds: input is a 1D array of uint32 values with periodic boundaries
// launch:<<<(N+255)/256, 256>>>(input)

__device__ int calculate_eca_73(unsigned int cell) {
    unsigned int left = (cell << 30) | (cell >> 2);
    unsigned int right = (cell << 1) | (cell >> 31);
    return (left & 4) | ((left & 2) ^ (right & 2)) | (right & 1);
}

extern "C" __global__ void kernel_entry(unsigned int* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    unsigned int cell = input[idx];
    input[idx] = calculate_eca_73(cell);
}
