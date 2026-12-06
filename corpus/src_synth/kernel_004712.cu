// task: Sort `float` array in-place using a hybrid QuickSort with Merge sort for partitions
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - float array to sort, n - number of elements in the array
// bounds: n >= 1
// launch: grid-stride loop with blockDim.x <= 256

extern "C" __global__ void kernel_entry(float* A, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsize = blockDim.x;
    const int gsize = gridDim.x;

    // Calculate global index
    long long global_index = bid * bsize + tid;

    if (global_index < n) {
        float key = A[global_index];
        int i = global_index - 1;

        while (i >= 0 && A[i] > key) {
            A[i + 1] = A[i];
            i--;
        }
        A[i + 1] = key;
    }

    if (tid < 128) { __syncthreads(); } // Introduce barrier divergence
}
