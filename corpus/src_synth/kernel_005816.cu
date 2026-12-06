// task: Generic permutation network (configurable P-box, `__byte_perm`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, n: number of elements
// bounds: 0 <= n
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(char* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        char permuted = __byte_perm(input[idx], 0, 0);
        // Removed the __syncthreads() here
        input[idx] = permuted; // Race condition here
    }
}
