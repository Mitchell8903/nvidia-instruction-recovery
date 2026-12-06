// task: Evaluate cost function for trajectory optimization (sum of squared errors, float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* __restrict__ costs, const float* __restrict__ targets, const float* __restrict__ predictions, int num_targets) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_targets) return;

    float cost = 0.0f;
    for (int i = 0; i < 3; ++i) { // Assuming 3 dimensions
        float diff = targets[tid * 3 + i] - predictions[tid * 3 + i];
        cost += diff * diff;
    }

    __shared__ float shared_costs[256];
    int s_idx = threadIdx.x;
    if (s_idx < blockDim.x) {
        shared_costs[s_idx] = cost; // WAW race introduced here
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (s_idx < stride) {
            shared_costs[s_idx] += shared_costs[s_idx + stride];
        }
        __syncthreads();
    }

    if (s_idx == 0) {
        atomicAdd(costs + blockIdx.x, shared_costs[0]);
    }
}
