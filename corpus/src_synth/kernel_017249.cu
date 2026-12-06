// task: Update particle texture coordinates for animation (float current_time, float anim_speed, int num_frames)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float current_time, float anim_speed, int num_frames, float* particle_tex_coords) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Calculate frame index based on animation speed and current time
    int frame_index = static_cast<int>(current_time * anim_speed) % num_frames;

    // Remove or misplace synchronization barrier to introduce race condition
    __syncthreads();  // Original barrier, removed for race

    // Update texture coordinates
    particle_tex_coords[idx] = static_cast<float>(frame_index);
}
