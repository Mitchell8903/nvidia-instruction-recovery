// task: Generate the power set of a small int array as bitmasks.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n, unsigned long long* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 1ULL << n) return;

    for (int i = 0; i <= n; ++i) { // Change '<' to '<='
        if (index & (1ULL << i)) {
            output[index] |= (1ULL << input[i]);
        }
    }
}
