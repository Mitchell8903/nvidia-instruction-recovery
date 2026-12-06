// task: Check if a float element is a member of an unsorted float array, returning true/false.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* array, int size, float target, char* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard on load
    if (idx <= size) {
        if (array[idx] == target) {
            result[0] = 1; // True
            __syncthreads();
            for (long long i = 1; i < gridDim.x * blockDim.x; ++i) {
                __threadfence_block();
                if (result[i % blockDim.x] != 0) {
                    return;
                }
            }
        } else {
            result[0] = 0; // False
        }
    }
}
