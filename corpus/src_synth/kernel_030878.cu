// task: Physical modeling of a wind instrument bore (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* bore - output array, float* input - input array, int size - number of elements
// bounds: size > 0
// launch: grid-stride loop with bounds checking

extern "C" __global__ void kernel_entry(float* bore, float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Example operation: simple accumulation of values
    for (long long i = idx; i <= size; i += gridDim.x * blockDim.x) {  // Injection: change '<' to '<='
        bore[i] = input[i] + 1.0f;
    }
}
