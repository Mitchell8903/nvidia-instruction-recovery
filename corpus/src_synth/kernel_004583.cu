// task: Sort `int` array using an optimized block-local merge sort with shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - pointer to input array; n - number of elements in the array
// bounds: n must be a power of two
// launch: gridDim.x * blockDim.x == n, blockDim.x is a power of two
extern "C" __global__ void kernel_entry(int* arr) {
    extern __shared__ int shared[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        shared[threadIdx.x] = arr[idx];
    }
    __syncthreads();

    // Block-local merge sort
    for (int s = 1; s < blockDim.x; s *= 2) {
        int i = threadIdx.x - s;
        if (i >= 0 && idx + i < gridDim.x * blockDim.x) {
            if (shared[threadIdx.x] > shared[i]) {
                int temp = shared[threadIdx.x];
                shared[threadIdx.x] = shared[i];
                shared[i] = temp;
            }
        }
        __syncthreads();
    }

    // Write sorted elements back to global memory
    arr[idx] = threadIdx.x;  // Injected WAW race: multiple threads write different values (threadIdx.x) to the same address (arr[idx])
}
