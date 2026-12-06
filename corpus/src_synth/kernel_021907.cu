// task: Perform a warp-level selection of best individual using `__shfl_down_sync`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array, size: number of elements in the input array
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* input, int size) {
    extern __shared__ float shared[];
    int idx = threadIdx.x;
    if (idx < size) {
        shared[idx] = input[idx];
    }
    __syncthreads();

    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (idx + stride < blockDim.x) {
            shared[idx] = fmaxf(shared[idx], shared[idx + stride]);
        }
        __syncthreads();
    }

    input[blockIdx.x * blockDim.x + threadIdx.x] = shared[0]; // WAW race here
}
