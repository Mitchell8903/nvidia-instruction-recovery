// task: Top-K selection (select K largest values and their indices), float32.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output_values, int* output_indices, int n, int k) {
    __shared__ float s_values[512];
    __shared__ int s_indices[512];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n) {  // Injected out-of-bounds write
        s_values[tid] = input[i];  // Injected oob_write here
        s_indices[tid] = i;
    } else {
        s_values[tid] = -__FLT_MAX__;
        s_indices[tid] = -1;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && s_values[tid] < s_values[tid + s]) {
            float tmp = s_values[tid];
            int idx_tmp = s_indices[tid];
            s_values[tid] = s_values[tid + s];
            s_indices[tid] = s_indices[tid + s];
            s_values[tid + s] = tmp;
            s_indices[tid + s] = idx_tmp;
        }
        __syncthreads();
    }

    if (tid < k) {
        output_values[tid] = s_values[tid];
        output_indices[tid] = s_indices[tid];
    }
}
