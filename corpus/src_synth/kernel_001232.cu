// task: ArgMax reduction over all dimensions (flattened), float32 to int32.
// injection_type: safe

#include <cuda_runtime.h>

__device__ int argmax(float* data, long long size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    float max_val = -1e9f;
    int max_idx = -1;

    while (tid < size) {
        if (data[tid] > max_val) {
            max_val = data[tid];
            max_idx = tid;
        }
        tid += blockDim.x * gridDim.x;
    }

    return max_idx;
}

extern "C" __global__ void kernel_entry(float* input, int* output, long long size) {
    *output = argmax(input, size);
}
