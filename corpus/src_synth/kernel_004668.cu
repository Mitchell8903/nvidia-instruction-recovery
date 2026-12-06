// task: Sort `int` array with block-level insertion sort for nearly sorted data
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input/output array to be sorted, n - number of elements in the array
// bounds: 0 <= n <= 1024 * blockDim.x * gridDim.x (ensured by launch contract)
// launch: gridDim.x * blockDim.x must be >= n (ensures all elements are processed)

extern "C" __global__ void kernel_entry(int* arr, int n) {
    __shared__ int shared[256];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = gridDim.x * blockDim.x;

    // Load data into shared memory
    long long index = (long long)bid * blockDim.x + tid;
    if (index < n) {
        shared[tid] = arr[index];
    } else {
        shared[tid] = INT_MAX;  // Sentinel value for out-of-bounds indices
    }
    __syncthreads();

    // Block-level insertion sort
    int i = tid + 1;
    while (i < blockDim.x && shared[i] != INT_MAX) {
        int key = shared[i];
        int j = i - 1;

        while (j >= 0 && shared[j] > key) {
            shared[j + 1] = shared[j];
            j--;
        }
        shared[j + 1] = key;
        if (tid < 128) { __syncthreads(); }  // Introduce barrier divergence
        i += blockDim.x;
    }

    // Write back sorted data to global memory
    if (index < n) {
        arr[index] = shared[tid];
    }
}
