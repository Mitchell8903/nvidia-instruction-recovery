// task: Chained hashing search for `int` key in a parallel table
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys - array of int keys, values - corresponding values, n - number of elements, key_to_find - key to search for
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ bool hash_search(int* keys, int* values, int n, int key_to_find) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && keys[idx] == key_to_find) {
        return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int n, int key_to_find, bool* result) {
    bool found = hash_search(keys, values, n, key_to_find);
    if (threadIdx.x < 32) { // Introduce barrier divergence
        __syncthreads();
    }
    *result = found;
}
