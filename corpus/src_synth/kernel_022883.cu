// task: Perform global best reduction (half) across multiple GPU devices using a distributed reduction pattern (kernel for local part).
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to the array of data on device
//         output     - pointer to the result on device
// bounds: size is even and a multiple of blockDim.x * gridDim.x
// launch: block_size must be a power of 2, grid_dim should be adjusted accordingly

__device__ float half_reduce(float* input, int tid) {
    __shared__ float sdata[512];
    sdata[tid] = input[tid];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    return sdata[0];
}

extern "C" __global__ void kernel_entry(float* input_data, float* output, int size) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = blockDim.x * gridDim.x;

    if (tid >= size / 2) return;

    float local_min = half_reduce(input_data + bid * blockDim.x * 2, tid);
    __syncthreads();

    if (tid == 0) {
        output[bid] = local_min;
    }
}
