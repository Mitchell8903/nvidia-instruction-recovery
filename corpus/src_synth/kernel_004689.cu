// task: Sort `int` array using a custom bitonic compare-exchange network
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array of ints, size: number of elements in the array
// bounds: size is a power of 2
// launch: grid-size = ceil(size/512), block-size = min(512, size)
extern "C" __global__ void kernel_entry(int* input, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x << 1;

    __shared__ int shared[512];
    shared[tid] = input[bid];
    __syncthreads();

    for (int s = 1; s < size; s <<= 1) {
        const int j = bid ^ s;
        if (j < size) {
            // Removed conditional logic and atomic operations
            shared[tid] = input[j] > shared[tid] ? input[j] : shared[tid];
            shared[j] = input[j] <= shared[j] ? input[j] : shared[j];
        }
        __syncthreads();
    }

    input[bid] = shared[tid];
}
