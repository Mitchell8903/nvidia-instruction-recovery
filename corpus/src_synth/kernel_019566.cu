// task: Compute symmetric transfer error for Homography (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* H,
    const float* src_pts,
    const float* dst_pts,
    float* errors,
    int num_points) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    __shared__ float shared_H[9];
    if (threadIdx.x < 9) {
        shared_H[threadIdx.x] = H[threadIdx.x];
    }
    // Removed __syncthreads()

    float src_x = src_pts[idx * 2];
    float src_y = src_pts[idx * 2 + 1];
    float dst_x = dst_pts[idx * 2];
    float dst_y = dst_pts[idx * 2 + 1];

    // Apply homography
    float x1 = shared_H[0] * src_x + shared_H[1] * src_y + shared_H[2];
    float y1 = shared_H[3] * src_x + shared_H[4] * src_y + shared_H[5];
    float w1 = shared_H[6] * src_x + shared_H[7] * src_y + shared_H[8];

    // Normalize
    x1 /= w1;
    y1 /= w1;

    // Compute squared error
    float dx = dst_x - x1;
    float dy = dst_y - y1;
    errors[idx] = dx * dx + dy * dy;
}
