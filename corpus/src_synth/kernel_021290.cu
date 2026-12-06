// task: Initialize float particle positions in N-dimensions
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, int n, int dimensions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * dimensions) return;

    for (int d = 0; d < dimensions; ++d) {
        int pos_idx = idx * dimensions + d;
        positions[pos_idx] = static_cast<float>(pos_idx); // Example initialization
    }
}
