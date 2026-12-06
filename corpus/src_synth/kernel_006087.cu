// task: Batched field addition (a+b) in GF(2^m) using XOR for m=256.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input array 1, b - input array 2, c - output array, n - number of elements in each array
// bounds: a, b, and c are valid pointers; n is positive
// launch: one block per element, grid-stride loop

extern "C" __global__ void kernel_entry(char* a, char* b, char* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Inject WAW data race by removing the atomicity
    c[idx] = a[idx] ^ b[idx];  // Replaced with non-atomic write

    // Inject WAW data race by removing the serialization
    // No additional change needed for this specific example as there is no conditional guard to remove
}
