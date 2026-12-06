// task: JFA propagation step (float, 2-pixel jump, update ID and coords).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   prev_id: previous ID array, prev_coords: previous coordinates array, next_id: next ID array, next_coords: next coordinates array, n_pixels: number of pixels, jump_dist: jump distance
// bounds: prev_id, prev_coords, next_id, next_coords are 2D arrays with dimensions [n_pixels][2], jump_dist is a float
// launch: gridDim.x = (n_pixels + blockDim.x - 1) / blockDim.x

__device__ __forceinline__ void update_next(float& next_x, float& next_y, float prev_x, float prev_y, float jump_dist) {
    float dx = next_x - prev_x;
    float dy = next_y - prev_y;
    float dist = sqrtf(dx * dx + dy * dy);
    if (dist > jump_dist) {
        float norm_dx = dx / dist;
        float norm_dy = dy / dist;
        next_x = prev_x + norm_dx * jump_dist;
        next_y = prev_y + norm_dy * jump_dist;
    }
}

extern "C" __global__ void kernel_entry(float* prev_id, float* prev_coords, float* next_id, float* next_coords, int n_pixels, float jump_dist) {
    long long pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel_idx >= n_pixels) return;

    float prev_x = prev_coords[pixel_idx * 2];
    float prev_y = prev_coords[pixel_idx * 2 + 1];
    float next_x = next_coords[pixel_idx * 2];
    float next_y = next_coords[pixel_idx * 2 + 1];

    update_next(next_x, next_y, prev_x, prev_y, jump_dist);

    __syncthreads(); // Remove this barrier

    next_coords[pixel_idx * 2] = next_x;
    next_coords[pixel_idx * 2 + 1] = next_y;
}
