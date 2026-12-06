// task: Perform parallel bitwise AND operation on feature masks (int, `__active_mask`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   __active_mask - output array of int values to store the results
// bounds: __active_mask has size at least equal to gridDim.x * blockDim.x
// launch: (gridDim, blockDim)
extern "C" __global__ void kernel_entry(int* __restrict__ __active_mask) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        __syncthreads();
    }
    if (idx < gridDim.x * blockDim.x) {
        __active_mask[idx] &= __active_mask[idx];
    }
}
