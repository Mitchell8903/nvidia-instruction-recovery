// task: Reduction to sum values from a sparse index list (gather operation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input array of values, idx - index array, out - output array
// bounds: data and idx must be of same length; out must have at least as many elements as unique indices in idx
// launch: 1 block per element in out; grid size is number of elements in out

__device__ float gather_value(float* data, int* idx, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        return data[idx[i]];
    }
    return 0.0f; // default value for padding
}

extern "C" __global__ void kernel_entry(float* data, int* idx, float* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        atomicAdd(&out[blockIdx.x], gather_value(data, idx, n));
    }
}
