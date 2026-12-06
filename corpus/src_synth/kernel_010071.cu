// task: Average discounted European put payoffs (float) using block-level shared memory reduction.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* inputs, float* outputs, int n) {
    extern __shared__ float s_data[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int pid = bid * blockDim.x + tid;
    
    if (pid >= n) return;

    s_data[tid] = inputs[pid];
    // Removed __syncthreads()

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) outputs[bid] = s_data[0];
}
