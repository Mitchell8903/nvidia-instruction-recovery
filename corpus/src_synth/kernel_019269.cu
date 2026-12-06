// task: Subpixel refinement using 3-point quadratic fit (float costs to float disparity)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cost_l: left image costs, cost_r: right image costs, disp_out: disparity output, width: image width, height: image height
// bounds: cost_l and cost_r must be at least 3 elements wide for each pixel, disp_out must be at least as large as the input images
// launch: grid stride loop, assume valid launch config

__device__ float quadratic_fit(float x0, float x1, float x2) {
    float a = (x0 + x2 - 2 * x1) / 2;
    float b = (x2 - x0) / 2;
    return -b / (2 * a);
}

extern "C" __global__ void kernel_entry(float* cost_l, float* cost_r, float* disp_out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float left_costs[3], right_costs[3];
    int idx_l = y * width + x;
    int idx_r = idx_l - 1;

    // Load 3 costs from left and right images
    left_costs[0] = cost_l[idx_l];
    left_costs[1] = cost_l[idx_l + width]; // Original line
    left_costs[2] = cost_l[idx_l + 2 * width];

    if (x > 0) {
        right_costs[0] = cost_r[idx_r + 1]; // Modified line: out-of-bounds read
        right_costs[1] = cost_r[idx_r + width];
        right_costs[2] = cost_r[idx_r + 2 * width];
    } else {
        right_costs[0] = __int_as_float(0x7F800000); // NaN
        right_costs[1] = __int_as_float(0x7F800000); // NaN
        right_costs[2] = __int_as_float(0x7F800000); // NaN
    }

    __syncthreads();

    if (x > 0) {
        float disp_l = quadratic_fit(left_costs[0], left_costs[1], left_costs[2]);
        float disp_r = quadratic_fit(right_costs[0], right_costs[1], right_costs[2]);

        // Simple averaging for now
        disp_out[idx_l] = (disp_l + disp_r) / 2;
    }
}
