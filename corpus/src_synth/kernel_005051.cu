// task: Search `int` array for first occurrence of `0xFFFFFFFF`
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_input - input array to search
// bounds: None
// launch: grid-stride loop, any positive grid/block size is valid

__device__ int find_first_ffffffff(int* d_input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < n) {
        if (d_input[idx] == 0xFFFFFFFF && threadIdx.x % 2 == 0) { // Introduce divergence
            return idx;
        }
        idx += gridDim.x * blockDim.x;
    }
    return -1; // Return -1 if not found
}

extern "C" __global__ void kernel_entry(int* d_input, int n, int* d_result) {
    int result = find_first_ffffffff(d_input, n);
    d_result[0] = result;
}
