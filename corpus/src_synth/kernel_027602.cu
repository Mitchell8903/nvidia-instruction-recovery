// task: CABAC decode one regular symbol using probability (P_LPS)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *output, const char *input, int *probabilities, int length) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= length) return;

    char symbol = input[idx];
    int p_lps = probabilities[idx];

    if (symbol == 0) {
        output[idx] = 1; // LPS
    } else {
        output[idx] = 0; // MPS
    }
}
