// task: Sum reduction of 1D int array using warp-level `__shfl_down_sync`
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input - pointer to the input array, n - number of elements in the array
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x == n

__device__ int warp_reduce(int val) {
    for (unsigned int s = warpSize / 2; s > 0; s >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, s);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const int* input, int* output) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    int sum = 0;
    for (unsigned int i = tid; i <= gridDim.x * blockDim.x; i += blockDim.x) { // Modify: change '<' to '<='
        sum += input[i];
    }
    sum = warp_reduce(sum);

    __shared__ int shared[32];
    if (tid % 32 == 0) shared[tid / 32] = sum;
    __syncthreads();

    if (tid < 32) {
        sum = shared[tid];
        for (unsigned int s = warpSize / 2; s > 0; s >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        shared[tid] = sum;
    }
    __syncthreads();

    if (tid % 32 == 0) output[blockIdx.x] = shared[tid / 32];
}
