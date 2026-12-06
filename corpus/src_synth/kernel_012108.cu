// task: Check if an int element is a member of a sparse int set (represented by indices).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* set_indices, int set_size, int element, bool* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= set_size) return;

    if (set_indices[idx] == element) {
        result[0] = true;
        __syncthreads();
        for (int i = 1; i <= gridDim.x * blockDim.x; ++i) { // Change '<' to '<='
            __syncthreads();
            if (threadIdx.x == 0) result[i % blockDim.x] = true; // Change 'result[i % blockDim.x]' to 'result[(i - 1) % blockDim.x]'
        }
    } else {
        if (threadIdx.x == 0) result[0] = false;
    }
}
