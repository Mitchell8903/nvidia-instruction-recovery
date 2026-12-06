// task: Cartesian product of two int arrays, outputting the elements and their sum.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input array 1
// bounds: a is at least size x * y
// launch: gridDim.x = x, blockDim.x = y
extern "C" __global__ void kernel_entry(const int* a, const int* b, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    int valA = a[idx];
    for (int j = 0; j < blockDim.y; ++j) {
        int valB = b[j];
        // Injected WAW data race: replace atomicAdd with plain non-atomic write
        output[idx * blockDim.y + j] += valA + valB;
    }
}
