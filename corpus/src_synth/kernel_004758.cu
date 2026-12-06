// task: Sort `int` array into sorted buckets, then merge buckets (bucket sort variant)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input array of integers to sort
// bounds: arr must be a valid pointer to at least size elements
// launch: gridDim.x * blockDim.x = size, blockSize must divide size evenly
extern "C" __global__ void kernel_entry(int* arr) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = gridDim.x * blockDim.x;

    // Shared memory for bucket sort
    __shared__ int sharedArr[256];

    // Copy data to shared memory
    if (gid < size) {
        sharedArr[tid] = arr[gid];
    }
    __syncthreads();

    // Perform bubble sort within each block
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            if (sharedArr[tid] > sharedArr[tid + s]) { // Out-of-bounds read here
                int temp = sharedArr[tid];
                sharedArr[tid] = sharedArr[tid + s];
                sharedArr[tid + s] = temp;
            }
        }
        __syncthreads();
    }

    // Write sorted block back to global memory
    if (gid < size) {
        arr[gid] = sharedArr[tid];
    }
}
