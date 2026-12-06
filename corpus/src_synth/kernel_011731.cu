// task: Quadratic probing extract all keys (int key) into a global array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key - input keys array, n - number of elements in key array
// bounds: 0 <= key[i] < gridDim.x * blockDim.x for all i in [0, n)
// launch: minimum 1 block with at least 1 thread

extern "C" __global__ void kernel_entry(int* key, int* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Introduce out-of-bounds read
        output[idx] = key[idx];
    }
}
