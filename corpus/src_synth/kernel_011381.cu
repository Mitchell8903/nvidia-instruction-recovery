// task: Reduction of sum of absolute differences between two float arrays
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float safe_access(float* arr, int idx) {
    return (idx >= 0 && idx <= blockDim.x * gridDim.x) ? arr[idx] : 0.0f; // Injected oob_write vulnerability here
}

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < blockDim.x * gridDim.x) {
        shared[tid] = safe_access(input1, gid) - safe_access(input2, gid);
    }
    __syncthreads();

    // Reduce the sum of absolute differences in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}
