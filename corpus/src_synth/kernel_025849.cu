// task: Calculate sample variance of floats using atomics and normal samples.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input float array, n - number of elements
// bounds: n > 0, data[i] is finite for all i in [0, n-1]
// launch: grid-stride loop over samples

__device__ __forceinline__ float atomicAddFloat(float* address, float val) {
    int *address_as_int = (int*)address;
    int old = *address_as_int, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_int, assumed, __float_as_int(val + __int_as_float(assumed)));
    } while (assumed != old);
    return __int_as_float(old);
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = data[tid];
    __syncthreads();

    // Reduce to find mean
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float mean = (blockDim.x == 256) ? shared_data[0] / blockDim.x : shared_data[threadIdx.x];

    // Reduce to find variance
    shared_data[threadIdx.x] -= mean;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float variance = (blockDim.x == 256) ? shared_data[0] * shared_data[0] / (blockDim.x * blockDim.x) : shared_data[threadIdx.x] * shared_data[threadIdx.x];

    if (threadIdx.x == 0) {
        atomicAddFloat(result, variance);
    }
}
