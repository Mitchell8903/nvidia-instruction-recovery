// task: Refine cluster positions using a weighted average (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos (output), weight (input), count (input)
// bounds: gridDim.x * blockDim.x == number of clusters, each thread processes one cluster
// launch: 1D block, 1D grid

__device__ float wavg(float a, float b, float wa, float wb) {
    return (a * wa + b * wb) / (wa + wb);
}

extern "C" __global__ void kernel_entry(float* pos, const float* weight, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= count) return;

    float new_pos = 0.0f;
    float total_weight = 0.0f;

    for (int i = 0; i < count; ++i) {
        if (i == idx) continue;
        new_pos = wavg(new_pos, pos[i], total_weight, weight[i]);
        total_weight += weight[i];
    }

    __syncthreads();

    pos[idx] = new_pos;
}
