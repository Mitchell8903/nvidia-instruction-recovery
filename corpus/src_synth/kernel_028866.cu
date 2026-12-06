// task: Compute 2D point-to-segment distance (float, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* points_x,  // x coordinates of points
    const float* points_y,  // y coordinates of points
    const float* segments_start_x,  // x coordinates of segment start points
    const float* segments_start_y,  // y coordinates of segment start points
    const float* segments_end_x,  // x coordinates of segment end points
    const float* segments_end_y,  // y coordinates of segment end points
    float* distances,            // output array for distances
    int num_points,              // number of points
    int num_segments             // number of segments
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_points * num_segments) return;

    int point_idx = tid / num_segments;
    int segment_idx = tid % num_segments;

    float px = points_x[point_idx];
    float py = points_y[point_idx];

    // Move the synchronization barrier before the write to introduce a RAW race
    __syncthreads();

    float sx1 = segments_start_x[segment_idx];
    float sy1 = segments_start_y[segment_idx];
    float sx2 = segments_end_x[segment_idx];
    float sy2 = segments_end_y[segment_idx];

    // Vector from point to segment start
    float vx = px - sx1;
    float vy = py - sy1;

    // Vector along the segment
    float seg_len = sqrtf((sx2 - sx1) * (sx2 - sx1) + (sy2 - sy1) * (sy2 - sy1));
    if (seg_len == 0.0f) {
        distances[tid] = sqrtf(vx * vx + vy * vy);
        return;
    }

    // Vector along the segment
    float seg_vx = (sx2 - sx1) / seg_len;
    float seg_vy = (sy2 - sy1) / seg_len;

    // Projection of point onto the segment
    float proj = vx * seg_vx + vy * seg_vy;

    if (proj <= 0.0f) {
        distances[tid] = sqrtf(vx * vx + vy * vy);
    } else if (proj >= seg_len) {
        float dx = px - sx2;
        float dy = py - sy2;
        distances[tid] = sqrtf(dx * dx + dy * dy);
    } else {
        // Distance from point to segment line
        float perp_vx = vy / seg_len;
        float perp_vy = -vx / seg_len;
        distances[tid] = sqrtf(perp_vx * perp_vx + perp_vy * perp_vy);
    }
}
