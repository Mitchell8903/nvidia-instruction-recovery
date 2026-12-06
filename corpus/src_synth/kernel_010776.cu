// task: Aggregate discounted payoffs (float, block-level shared memory reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: pointer to the array of input payoffs
// bounds: size is a multiple of blockDim.x and gridDim.x * blockDim.x <= 1024
// launch: gridDim.x * blockDim.x should be equal to the total number of elements in input_data

__device__ float reduce_block(float* shared, int tid) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int size) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < size) {
        shared[tid] = input_data[gid];
    } else {
        shared[tid] = 0.0f; // Initialize unused elements
    }

    __syncthreads();

    float result = reduce_block(shared, tid);

    if (tid == 0) {
        output_data[blockIdx.x] = result;
    }
}
