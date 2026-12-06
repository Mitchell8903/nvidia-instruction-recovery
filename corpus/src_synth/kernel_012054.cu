// task: Deduplicate a sorted int array, handling multiple duplicates for each value.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input sorted array, output: output deduplicated array, len: length of the array
// bounds: input must be sorted, 0 <= len <= 1024
// launch: grid size of 1, block size of up to 512

extern "C" __global__ void kernel_entry(int* input, int* output, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= len - 1) return;

    // Initialize shared memory
    __shared__ int s_input[512];
    s_input[threadIdx.x] = (idx < len) ? input[idx] : 0;
    __syncthreads();

    // Deduplicate logic
    if (threadIdx.x == 0) {
        output[blockIdx.x] = s_input[threadIdx.x];
    }
    for (int i = 1; i <= threadIdx.x + 1; ++i) { // Injected oob_read here
        if (s_input[i] != s_input[0]) {
            output[blockIdx.x + i / blockDim.x] = s_input[i];
            break;
        }
    }

    __syncthreads();
}
