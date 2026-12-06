// task: Evaluate multi-modal transport options (float, cost calculation for segments).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* costs - input array of transportation costs
// bounds: N * M <= 65535 where N and M are dimensions of the costs matrix
// launch: Grid stride loop over the entire matrix

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* costs, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = blockDim.x * gridDim.x;

    for (long long i = idx; i < N * M; i += stride) {
        float cost = costs[i];
        // Clamp the cost to avoid extreme values
        costs[i] = clamp(cost, 0.0f, 100.0f);
    }
}
