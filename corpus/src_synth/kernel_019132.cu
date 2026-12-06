// task: Track sparse feature points over time (float, multiple frames, LK)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_prev_features: previous frame features [in], d_curr_features: current frame features [in], d_flow_field: flow field output [out]
// bounds: grid.x == number of points, blockIdx.x * blockDim.x + threadIdx.x must be within the range of feature points
// launch: each thread processes one point

extern "C" __global__ void kernel_entry(float* d_prev_features, float* d_curr_features, float* d_flow_field) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    float prev_x = d_prev_features[idx * 2];
    float prev_y = d_prev_features[idx * 2 + 1];
    float curr_x, curr_y;

    __shared__ float shared_curr[2];

    // Load current feature point into shared memory
    if (threadIdx.x < 2) {
        shared_curr[threadIdx.x] = d_curr_features[(idx + threadIdx.x) * 2 + blockIdx.y * gridDim.x * blockDim.x * 2];
    }
    __syncthreads();

    curr_x = shared_curr[0];
    curr_y = shared_curr[1];

    float dx = curr_x - prev_x;
    float dy = curr_y - prev_y;

    d_flow_field[idx * 2] = dx;
    d_flow_field[idx * 2 + 1] = dy;
}
