// task: Group hits into segments based on angular proximity (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   hits[] - input array of hit angles, hits_count - number of hits, segment_angle - angle defining a segment
// bounds: 0 < segment_angle < π
// launch: gridDim.x * blockDim.x >= hits_count

extern "C" __global__ void kernel_entry(float* hits, int hits_count, float segment_angle, int* segments) {
    long long hit_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (hit_idx >= hits_count) return;

    float hit_angle = hits[hit_idx];

    for (long long j = 0; j < hit_idx; ++j) {
        float other_angle = hits[j];
        float angle_diff = fabs(hit_angle - other_angle);
        if (angle_diff > segment_angle && (2 * M_PI - angle_diff) > segment_angle) {
            segments[hit_idx] = j;
            break;
        }
    }

    __syncthreads();  // Removed syncthreads here

    segments[hit_idx] = 0;  // Swap this line with the previous write
}
