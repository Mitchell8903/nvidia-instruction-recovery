// task: Replace substring in char array column.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, const char* substring, int inputLength, int substringLength) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inputLength) return;

    for (int i = 0; i <= inputLength - substringLength; ++i) {
        bool match = true;
        for (int j = 0; j < substringLength; ++j) {
            if (input[i + j] != substring[j]) {
                match = false;
                break;
            }
        }
        if (match) {
            output[idx] = '\0';  // Remove __syncthreads() here
            return;
        }
    }
    output[idx] = input[idx];
}
