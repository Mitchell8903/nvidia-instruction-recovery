// task: Perform track merging using a chi-squared comparison (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   track_data - input float array containing track data in the form [x1, y1, z1, x2, y2, z2, ...]
// bounds: gridDim.x * blockDim.x == number_of_tracks
// launch: 1D grid with each thread processing one track
extern "C" __global__ void kernel_entry(float* track_data, float* chi_squared_results) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= blockDim.x * gridDim.x) return;

    // Load track data for this thread
    const int track_index = tid * 6; // Each track has 6 points: x1, y1, z1, x2, y2, z2
    float p1x = track_data[track_index];
    float p1y = track_data[track_index + 1];
    float p1z = track_data[track_index + 2];
    float p2x = track_data[track_index + 3]; // Out-of-bounds read here: track_index + 3
    float p2y = track_data[track_index + 4];
    float p2z = track_data[track_index + 5];

    // Calculate chi-squared for this track
    float dx = p2x - p1x;
    float dy = p2y - p1y;
    float dz = p2z - p1z;
    float chi_squared = dx * dx + dy * dy + dz * dz;

    // Store the result
    chi_squared_results[tid] = chi_squared;
}
