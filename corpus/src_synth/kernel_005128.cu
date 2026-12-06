// task: Search `int` array for first element in a tree-like structure (e.g., heap property violated)
// injection_type: safe

// args:   arr: input int array; n: number of elements
// bounds: n > 0
// launch: grid-stride loop with n threads

#include <cuda_runtime.h>

__device__ bool is_leaf(int i, int n) {
    return (2 * i + 1 >= n);
}

extern "C" __global__ void kernel_entry(int* arr, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && !is_leaf(idx, n)) {
        int left_child = 2 * idx + 1;
        int right_child = 2 * idx + 2;
        if ((arr[idx] > arr[left_child]) || (right_child < n && arr[idx] > arr[right_child])) {
            // Violation of heap property
            // Set a special value to indicate violation
            arr[idx] = -1;
        }
    }
}
