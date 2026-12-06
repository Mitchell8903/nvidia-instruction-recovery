// task: Sort `float` array by group-exclusive Merge sort within each block
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr[] - input float array to be sorted, n - number of elements in the array
// bounds: 0 <= n <= gridDim.x * blockDim.x * 256
// launch: 1 block per array segment, with enough shared memory

extern "C" __global__ void kernel_entry(float* arr, int n) {
    extern __shared__ float sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = arr[i];
    } else {
        sdata[tid] = 1e30; // Sentinel value for out-of-bounds indices
    }
    // __syncthreads(); // Removed synchronization barrier

    // Merge sort within the block
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        int idx = tid * 2 * stride;
        if (idx + stride < blockDim.x) {
            if (sdata[idx] > sdata[idx + stride]) {
                float temp = sdata[idx];
                sdata[idx] = sdata[idx + stride];
                sdata[idx + stride] = temp;
            }
        }
    }

    // Write sorted data back to global memory
    __syncthreads(); // Added synchronization barrier after merge sort
    if (i < n) {
        arr[i] = sdata[tid];
    }
}
