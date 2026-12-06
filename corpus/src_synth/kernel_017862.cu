// task: Evaluate 4D motion primitive for kinodynamic path planning (float, precomputed trajectories).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input trajectory data, shape (N, 4)
//        out_data - output motion primitive values, shape (N, 1)
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

__device__ float distance(float x1, float y1, float z1, float w1, float x2, float y2, float z2, float w2) {
    return sqrtf(powf(x2 - x1, 2) + powf(y2 - y1, 2) + powf(z2 - z1, 2) + powf(w2 - w1, 2));
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float total_distance = 0.0f;
    for (int i = 1; i <= N; ++i) { // Change from < to <=
        total_distance += distance(
            in_data[idx * 4], in_data[idx * 4 + 1], in_data[idx * 4 + 2], in_data[idx * 4 + 3],
            in_data[(idx + i) % N * 4], in_data[(idx + i) % N * 4 + 1], in_data[(idx + i) % N * 4 + 2], in_data[(idx + i) % N * 4 + 3]
        );
    }

    out_data[idx] = total_distance / (N - 1);
}
