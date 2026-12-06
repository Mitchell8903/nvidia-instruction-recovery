// task: Batched modular negation (-A mod N) for 256-bit integers.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int* N, int batchSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(batchSize)) return;

    for (int i = 0; i < 9; ++i) { // Shifted loop upper-bound by +1
        output[idx * 32 + i * 4] = -input[idx * 32 + i * 4] % N[idx];
        output[idx * 32 + i * 4 + 1] = -input[idx * 32 + i * 4 + 1] % N[idx];
        output[idx * 32 + i * 4 + 2] = -input[idx * 32 + i * 4 + 2] % N[idx];
        output[idx * 32 + i * 4 + 3] = -input[idx * 32 + i * 4 + 3] % N[idx];
    }
}
