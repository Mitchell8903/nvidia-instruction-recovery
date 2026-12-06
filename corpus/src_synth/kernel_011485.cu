// task: Weighted average reduction of 1D float array (sum(A[i]*W[i])/sum(W[i]))
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float atomicAddFloat(float* address, float val) {
    unsigned int* address_as_ui = (unsigned int*)address;
    unsigned int old = *address_as_ui, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ui, assumed, __float_as_uint(val + __uint_as_float(assumed)));
    } while (assumed != old);
    return __uint_as_float(old);
}

__device__ float reduceSum(float* data, int N) {
    extern __shared__ float shared[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (i < N) {
        sum = data[i];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            sum += shared[tid + s];
        }
    }

    shared[tid] = sum;
    // Removed the sync here to introduce WAR data race
    // __syncthreads();

    return shared[0];
}

extern "C" __global__ void kernel_entry(float* A, float* W, float* result) {
    int N = blockDim.x * gridDim.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        atomicAddFloat(result, A[i] * W[i]);
    }
}
