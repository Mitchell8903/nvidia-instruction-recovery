// task: Perform a global sum of int values using warp shuffle primitives
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input - pointer to array of integers, N - number of elements in the array
// bounds: N must be a power of two
// launch: grid size 1, block size equal to warp size (32)
extern "C" __global__ void kernel_entry(int* input, int* output) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int sum = input[idx];

    // Warp shuffle down to accumulate sums
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
    }

    __syncthreads(); // Add synchronization here

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }
}
