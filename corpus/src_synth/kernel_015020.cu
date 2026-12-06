// task: Align detector modules based on track residuals (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_residual(float pos1, float pos2) {
    return pos1 - pos2;
}

extern "C" __global__ void kernel_entry(float* detector_positions, float* track_residuals, int num_detectors, int num_tracks) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_detectors * num_tracks)) return;

    const int detector_id = static_cast<int>(idx / num_tracks);
    const int track_id = idx % num_tracks;

    const float det_pos = detector_positions[detector_id];
    const float residual = track_residuals[track_id];

    // Example operation: adjust detector position based on residual
    detector_positions[detector_id + 1] += calculate_residual(det_pos, residual); // Out-of-bounds write

    __syncthreads();
}
