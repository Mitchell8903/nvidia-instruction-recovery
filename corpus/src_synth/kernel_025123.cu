// task: Mean Shift: Mark converged points using a boolean flag array
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: input data points (float)
// bounds: 0 <= i < N, 0 <= j < D
// launch: grid stride loop over all points, block size determines neighborhood size

__device__ float distance2(float x1, float y1, float x2, float y2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
}

extern "C" __global__ void kernel_entry(const float* data_in, int N, int D, int K, float threshold, bool* converged_flags) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;
    
    bool is_converged = true;
    for (int k = 0; k < K; ++k) {
        const int neighbor_idx = idx + k;
        if (neighbor_idx < N && distance2(data_in[idx * D], data_in[idx * D + 1], data_in[neighbor_idx * D], data_in[neighbor_idx * D + 1]) > threshold) {
            is_converged = false; // WAW race here
            break;
        }
    }
    
    converged_flags[idx] = is_converged;
}
