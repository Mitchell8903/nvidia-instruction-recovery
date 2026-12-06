// task: Softmax activation, float32, using warp-level reduction for sum.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    // Local memory to hold warp sums
    __shared__ float sdata[32];

    float sum = 0.0f;
    for (int i = tid; i < n; i += bdim) {
        sum += input[i];
    }

    // Warp-level reduction
    for (int s = 16; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
    }

    if (tid == 0) {
        // Write the warp sum to shared memory
        sdata[bid] = sum;
    }

    // Read the warp sum and compute the softmax
    float warp_sum = (tid < blockDim.x / 32) ? sdata[tid] : 0.0f;
    float local_sum = warp_sum;
    for (int i = 1; i <= tid / 32; ++i) {
        local_sum += sdata[bid - i];
    }

    if (tid == 0) {
        // Compute the softmax value
        output[bid] = exp(local_sum);
    }
}
