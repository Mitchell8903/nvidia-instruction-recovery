// task: Calculate population count (popc) for binary features (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input array of integers, output: output array for population counts
// bounds: input array size is gridDim.x * blockDim.x
// launch: launch with one block per element

extern "C" __global__ void kernel_entry(int* input, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int val = input[idx];
    int popc = 0;
    while (val != 0) {
        popc += val & 1;
        val >>= 1;
    }
    output[idx] = popc; // Removed __syncthreads()
}
