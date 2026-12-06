// task: Sort `float` array, where each warp sorts a small sub-array using shuffle intrinsics
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *data - input/output array to sort
// bounds: data points are contiguous in global memory
// launch: grid-stride loop, block size must be a power of 2
extern "C" __global__ void kernel_entry(float *data) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Each warp sorts a small sub-array using shuffle intrinsics
    if (tid < blockDim.x / 2) {
        float temp = data[idx];
        data[idx] = __shfl_sync(0xffffffff, temp, tid ^ 1);
        temp = data[idx + blockDim.x / 4]; // OOB READ HERE
        data[idx + blockDim.x / 4] = __shfl_sync(0xffffffff, temp, tid ^ (blockDim.x / 4));
        temp = data[idx + blockDim.x / 2];
        data[idx + blockDim.x / 2] = __shfl_sync(0xffffffff, temp, tid ^ (blockDim.x / 2));
    }

    __syncthreads();

    // Each thread writes the sorted sub-array back to global memory
    if (tid < blockDim.x / 2) {
        data[idx] = __shfl_sync(0xffffffff, data[idx], tid);
        data[idx + blockDim.x / 2] = __shfl_sync(0xffffffff, data[idx + blockDim.x / 2], tid);
    }

    __syncthreads();
}
