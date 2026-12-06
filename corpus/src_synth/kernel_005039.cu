// task: Find `float` elements that are unique across multiple input arrays
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a1: pointer to first array of floats, a2: pointer to second array of floats, n: number of elements in each array
// bounds: a1 and a2 must be non-null pointers, 0 < n <= 2^31-1
// launch: grid-stride loop, block size 256

__device__ bool is_unique(float* array, long long index, int size) {
    float value = array[index];
    for (long long i = 0; i < size; ++i) {
        if (i != index && array[i] == value) {
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* a1, float* a2, int n, char* output) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(n)) {
        return;
    }

    bool unique_a1 = is_unique(a1, global_id, n);
    bool unique_a2 = is_unique(a2, global_id, n);

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Odd threads skip the barrier

    output[global_id] = unique_a1 && unique_a2 ? 1 : 0;
}
