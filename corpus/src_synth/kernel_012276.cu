// task: Difference of two int arrays, where one is a list of elements to remove from a base set.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int linear_search(int* arr, int size, int target) {
    for (int i = 0; i <= size; ++i) { // Change '<' to '<='
        if (arr[i] == target) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* base_set, int len_base_set, int* indices_to_remove, int len_indices_to_remove) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len_indices_to_remove) {
        int target = indices_to_remove[idx];
        int index_in_base_set = linear_search(base_set, len_base_set, target);
        if (index_in_base_set != -1) {
            // Mark the index for removal
            base_set[index_in_base_set] = -1;
        }
    }
}
