// task: Fit primary vertex using tracks and beam spot constraint (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   tracks: pointer to array of track parameters (x, y, z, px, py, pz)
// bounds: tracks: max 1024 tracks per block, max 65536 blocks
// launch: gridDim.x * blockDim.x must be >= number of tracks

extern "C" __global__ void kernel_entry(const float* tracks, int num_tracks) {
    const int track_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (track_idx >= num_tracks) return;

    // Load track parameters
    float x = tracks[track_idx * 6];
    float y = tracks[track_idx * 6 + 1];
    float z = tracks[track_idx * 6 + 2];
    float px = tracks[track_idx * 6 + 3];
    float py = tracks[track_idx * 6 + 4];
    float pz = tracks[track_idx * 6 + 5];

    // Beam spot constraint (example: origin)
    const float beam_spot_x = 0.0f;
    const float beam_spot_y = 0.0f;
    const float beam_spot_z = 0.0f;

    // Calculate distance to beam spot
    float dx = x - beam_spot_x;
    float dy = y - beam_spot_y;
    float dz = z - beam_spot_z;
    float distance_squared = dx * dx + dy * dy + dz * dz;

    // Perform vertex fitting logic here (example: ignore tracks not at beam spot)
    if (distance_squared > 1.0f) return; // Threshold for ignoring track

    // Fit primary vertex (placeholder logic)
    // Example: accumulate weighted position
    extern __shared__ float shared_weighted_position[];
    const int shared_idx = threadIdx.x * 3;
    float weight = px / pz; // Simple weighting based on momentum
    shared_weighted_position[shared_idx] += x * weight;
    shared_weighted_position[shared_idx + 1] += y * weight;
    shared_weighted_position[shared_idx + 2] += z * weight;

    __syncthreads();

    if (threadIdx.x == 0) {
        float total_weight = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            total_weight += shared_weighted_position[i * 3 + 2];
        }
        // Remove the guard to cause WAW race
        // float primary_vertex_x = shared_weighted_position[0] / total_weight;
        // float primary_vertex_y = shared_weighted_position[1] / total_weight;
        // float primary_vertex_z = 0.0f; // Simplified example

        // Output or store the primary vertex here
    }
}
