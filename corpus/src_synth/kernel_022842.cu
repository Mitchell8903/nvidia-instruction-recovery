// task: Perform global best reduction (float) using a global atomic reduction across all blocks.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* data - input data array of floats
// bounds: int n       - number of elements in data
// launch: N x 1 threads per block, any grid size

__device__ float atomicMin(float* addr, float val) {
    float old = *addr;
    while (val < old) {
        old = atomicMin(addr, val);
    }
    return old;
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float local_min = data[idx];
    
    // Remove the sync here to create a WAR race
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            local_min = fmin(local_min, __shfl_down_sync(0xFFFFFFFF, data[idx + stride], stride));
        }
    }

    __syncthreads();

    // Write result for this block
    if (threadIdx.x == 0) {
        atomicMin(&data[blockIdx.x], local_min);
    }
}
