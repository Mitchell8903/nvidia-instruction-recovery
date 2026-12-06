// task: Block-level masked average reduction for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input array of floats to reduce, mask: binary mask where 1 means valid, n: size of the array
// bounds: 0 <= i < n for all access, mask[i] is either 0 or 1
// launch: gridDim.x * blockDim.x >= n

__device__ float masked_reduce(float* data, char* mask, int n) {
    extern __shared__ float sdata[];

    // Load data into shared memory
    int tid = threadIdx.x;
    sdata[tid] = (tid < n && mask[tid]) ? data[tid] : 0.0f;

    // Perform block-level reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
    }

    return tid == 0 ? sdata[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float* data, char* mask, float* result, int n) {
    *result = masked_reduce(data, mask, n);
}
