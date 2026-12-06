// task: Reduction of weighted sum of float array using `atomicAdd`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input array, weights: pointer to weight array, result: pointer to output variable
// bounds: data and weights are non-null, both have size N, result is non-null
// launch: gridDim.x * blockDim.x >= N

__device__ float atomicAddFloat(float* address, float value) {
    int *address_as_int = (int*)address;
    unsigned int old = atomicCAS(address_as_int, __float_as_int(*address), __float_as_int(value + *address));
    return __int_as_float(old);
}

extern "C" __global__ void kernel_entry(float* data, float* weights, float* result) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data and weights into shared memory
    if (gid < gridDim.x * blockDim.x) {
        shared[tid] = data[gid] * weights[gid];
    }
    __syncthreads();

    // Reduce within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        *result = shared[0]; // Injected non-atomic write
    }
}
