// task: Sort `int` array where values are limited to a small, known set (e.g., 1, 5, 10, 20)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input int array to sort
// bounds: in_data has at least n elements
// launch: grid-stride loop required for variable block sizes
extern "C" __global__ void kernel_entry(int* in_data, int n) {
    extern __shared__ int shared[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load data into shared memory with bounds check
    shared[threadIdx.x] = (idx < n) ? in_data[idx] : 0;
    __syncthreads();

    // Sort within shared memory using grid-stride loop
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && (threadIdx.x + s) < blockDim.x) {
            if (shared[threadIdx.x] > shared[threadIdx.x + s]) {
                int temp = shared[threadIdx.x];
                shared[threadIdx.x] = shared[threadIdx.x + s];
                shared[threadIdx.x + s] = temp;
            }
        }
        __syncthreads();
    }

    // Write sorted data back to global memory with bounds check
    if (idx < n) in_data[idx + 1] = shared[threadIdx.x]; // OOB write here
}
