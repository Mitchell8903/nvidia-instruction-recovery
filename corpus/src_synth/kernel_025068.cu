// task: Hierarchical: Store dendrogram structure using a parent array and merge heights
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   n - number of elements in the dataset
// bounds: n >= 1, n is power of 2
// launch: gridDim.x * blockDim.x == n / 2
extern "C" __global__ void kernel_entry(int* parent, float* merge_heights, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) {
        const int left_child = 2 * idx + 1;
        const int right_child = 2 * idx + 2;

        // Bounds check for parent array access
        if (left_child < n && right_child < n) {
            merge_heights[idx] = fmax(merge_heights[left_child], merge_heights[right_child]);
            parent[idx] = left_child;
        }
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
}
