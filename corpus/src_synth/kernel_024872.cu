// task: Find index of minimum value in a float vector.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int n, int* output) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_id >= n) return;

    s_data[tid] = input[global_id];
    // Removed the syncthreads here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float min_val = fmin(s_data[tid], s_data[tid + s]);
            s_data[tid] = min_val;
        }
        // Added syncthreads here
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = global_id - tid;
    }
}
