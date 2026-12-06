// task: Batched linear search `float` array for multiple target values
// injection_type: safe

#include <cuda_runtime.h>

__device__ int linear_search(float* arr, float target, int size) {
    for (int i = 0; i < size; ++i) {
        if (arr[i] == target) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(
    float* d_input,   // input array of floats
    float* d_targets,  // array of targets to search for
    int* d_results,     // output array for results
    int num_elements,   // number of elements in the input array
    int num_queries     // number of target queries
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_queries) {
        d_results[tid] = linear_search(d_input, d_targets[tid], num_elements);
    }
}
