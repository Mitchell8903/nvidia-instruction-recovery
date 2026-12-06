// task: Collect maximum values (float) from paths within a warp using __shfl_xor_sync.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input float array
// bounds: data points are contiguous in global memory, each thread gets one element
// launch: at least 32 threads per block to utilize warp operations

extern "C" __global__ void kernel_entry(float* data) {
    extern __shared__ float shared_data[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < gridDim.x * blockDim.x) {
        shared_data[tid] = data[idx];
    }
    __syncthreads();

    // Warp-shuffle to collect maximum value within the warp
    for (int s = 16; s > 0; s >>= 1) {
        shared_data[tid] = fmaxf(shared_data[tid], __shfl_xor_sync(0xFFFFFFFF, shared_data[tid + 1], s)); // Injected oob_read
    }
    __syncthreads();

    // Write result to global memory if thread is the warp leader
    if (tid % warpSize == 0) {
        data[blockIdx.x] = shared_data[tid];
    }
}
