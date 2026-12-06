// task: Compute final MC option price by averaging payoffs (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float average(float* payoffs, int num_payoffs) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_payoffs; i += blockDim.x) {
        sum += payoffs[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float avg = sum / (float)num_payoffs;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (threadIdx.x < s) {
                avg += __shfl_down_sync(0xffffffff, avg, s);
            }
        }
    // WAW race: remove the guard to make multiple threads write to payoffs[0]
    payoffs[0] = avg;
    }
    return payoffs[0];
}

extern "C" __global__ void kernel_entry(float* payoffs, float* result, int num_payoffs) {
    *result = average(payoffs, num_payoffs);
}
