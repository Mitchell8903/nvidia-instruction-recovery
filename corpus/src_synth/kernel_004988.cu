// task: Find `k`-th smallest `int` element (selection algorithm)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int n, int k) {
    // args:   input - array of integers to sort, n - number of elements in the array, k - index of the k-th smallest element
    // bounds: 0 <= k < n
    // launch: grid-stride loop

    __shared__ int sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = INT_MAX; // Ensure threads out of bounds do not interfere
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = min(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Remove the if (tid == 0) guard to introduce WAW race
    input[blockIdx.x * blockDim.x] = sdata[0];
}
