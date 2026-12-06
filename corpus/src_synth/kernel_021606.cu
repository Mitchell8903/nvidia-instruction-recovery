// task: Evaluate double objective function with shared memory accumulation for sum.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float safe_access(float* arr, int idx, int size) {
    return (idx >= 0 && idx < size) ? arr[idx] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    extern __shared__ float shared[];

    if (tid < size) {
        shared[tid] = safe_access(input1, tid, size) + safe_access(input2, tid, size);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
