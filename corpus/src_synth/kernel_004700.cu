// task: Sort `long long` array using global memory Radix sort for N=500000
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input/output array to be sorted, n - number of elements in the array
// bounds: n is a positive integer and arr contains valid long long integers
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(long long* arr, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    // Load data into shared memory
    __shared__ long long sdata[256];
    if (tid < n) {
        sdata[tid] = arr[bid * blockDim.x + tid];
    }
    __syncthreads();

    // Sort within each block using warp sort
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid - stride >= 0) { // Removed the second __syncthreads()
            sdata[tid] += sdata[tid - stride];
        }
    }

    // Write sorted data back to global memory
    if (tid < n) {
        arr[bid * blockDim.x + tid] = sdata[tid];
    }
}
