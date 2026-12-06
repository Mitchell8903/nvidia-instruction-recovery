// task: Identify if a barrier was hit (int boolean) along a path for an up-and-in option.
// injection_type: safe

#include <cuda_runtime.h>

// args:   path_data: pointer to device array of int values representing the path data, length: number of elements in path_data
// bounds: path_data must not be null, length > 0
// launch: gridDim.x * blockDim.x >= length

extern "C" __global__ void kernel_entry(int* path_data, int length, bool* barrier_hit) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        // Example operation: check for a specific value indicating a barrier
        if (path_data[idx] == 42) {
            barrier_hit[0] = true;
            return;
        }
    }
}
