// task: Compute path length using segmented scan (float, Cooperative Groups).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, float* lengths, int num_segments, int segment_size) {
    if (blockIdx.x >= num_segments || threadIdx.x >= segment_size) return;

    float segment_length = 0.0f;
    const long long idx = blockIdx.x * segment_size + threadIdx.x;

    for (int i = 0; i < segment_size - 1; ++i) {
        if (idx + i < num_segments * segment_size && idx + i + 1 < num_segments * segment_size) {
            float distance = distances[idx + i];
            segment_length += distance;
        }
    }

    __syncthreads(); // Remove this barrier
    lengths[blockIdx.x] = segment_length; // Swap the order of read and write
}
