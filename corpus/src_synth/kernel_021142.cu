// task: Generate random target positions for agents in a 3D space (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* targets, const int num_targets, float min_x, float max_x, float min_y, float max_y, float min_z, float max_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_targets) {
        targets[idx * 3] = __sinf(idx * 0.1f) * (max_x - min_x) + min_x; // Removed __syncthreads()
        targets[idx * 3 + 1] = __cosf(idx * 0.2f) * (max_y - min_y) + min_y;
        targets[idx * 3 + 2] = __tanhf(idx * 0.3f) * (max_z - min_z) + min_z;
    }
}
