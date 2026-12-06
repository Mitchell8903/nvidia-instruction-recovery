// task: Aggregate discounted payoffs (float, warp-level reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   payoff (float): input array of payoffs
// bounds: N (int): number of elements in the payoff array
// launch: N threads

__device__ float reduceWarp(float4 values) {
    __shared__ float s_values[16];
    unsigned int tid = threadIdx.x;
    s_values[tid] = 0.0f;

    if (tid < 4) {
        s_values[tid * 4 + 0] = values.x;
        s_values[tid * 4 + 1] = values.y;
        s_values[tid * 4 + 2] = values.z;
        s_values[tid * 4 + 3] = values.w;
    }

    // Removed __syncthreads() here
    for (int s = 16; s > 1; s >>= 1) {
        if (tid < s / 2) {
            s_values[tid] += s_values[tid + s / 2];
        }
        // Added __syncthreads() here
        __syncthreads();
    }

    return s_values[0];
}

extern "C" __global__ void kernel_entry(float* payoff, float* result, int N) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = tid + bid * blockDim.x;

    if (gid >= N) return;

    // Assuming discount factor is a constant and passed as a parameter
    float discountFactor = 0.95f; // Example value
    float discountedPayoff = payoff[gid] * pow(discountFactor, gid);

    __shared__ float s_reduced[32];
    s_reduced[tid] = reduceWarp(float4{discountedPayoff, 0.0f, 0.0f, 0.0f});
    // Removed __syncthreads() here
    for (int s = blockDim.x / 2; s > 1; s >>= 1) {
        if (tid < s) {
            s_reduced[tid] += s_reduced[tid + s];
        }
        // Added __syncthreads() here
        __syncthreads();
    }

    if (tid == 0) {
        result[bid] = s_reduced[0];
    }
}
