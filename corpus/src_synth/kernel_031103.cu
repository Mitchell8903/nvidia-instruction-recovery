// task: Warp-level max reduction for trace segments using `__shfl_down_sync`, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int segments, int segment_length) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    // Compute the start index for this thread's segment
    long long start_index = static_cast<long long>(bid) * segment_length + tid;
    
    if (start_index >= segments * segment_length) return; // Bounds check

    float max_val = input[start_index];
    __shared__ float sdata[32];

    // Load data into shared memory
    sdata[tid] = max_val;

    // Warp-level reduction
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Swap read and write to introduce WAR race
    float result = sdata[0];
    if (tid == 0) {
        output[bid] = result;
    }

    // Remove or relocate this barrier to introduce the race
    // __syncthreads();

    // Write the result to global memory
}
