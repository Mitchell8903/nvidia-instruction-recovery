// task: Filter char array column using starts_with predicate.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* input, const char* prefix, char* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    bool matches = true;
    for (int i = 0; i < prefix[0]; ++i) {
        if (input[idx + i] != prefix[i]) {
            matches = false;
            break;
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
    output[idx] = matches ? input[idx] : '\0';
}
