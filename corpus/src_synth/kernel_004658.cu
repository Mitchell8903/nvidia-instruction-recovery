// task: Sort `int` array using a parallel heap-select algorithm for Top-K
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr - input int array to sort; k - number of top elements to select
// bounds: arr is not null, 0 <= k <= n, n is grid size * block size
// launch: grid size * block size >= n

extern "C" __global__ void kernel_entry(int* arr, int k) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ int shared_arr[256];
    shared_arr[threadIdx.x] = arr[idx];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && idx + stride <= gridDim.x * blockDim.x) { // Change to <=
            int other = shared_arr[threadIdx.x + stride];
            if (shared_arr[threadIdx.x] < other) {
                shared_arr[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }

    arr[idx] = shared_arr[0];
}
