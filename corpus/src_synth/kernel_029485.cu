// task: Detect potential collisions between moving AABBs over a time step (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   aabb1_pos: positions of AABBs (float), aabb1_dim: dimensions of AABBs (float)
// bounds: aabb1_pos is [0, 3*N] where N is the number of AABBs; aabb1_dim is [0, 6*N]
// launch: 1D launch with at least N blocks and 1 thread per block
extern "C" __global__ void kernel_entry(float* aabb1_pos, float* aabb1_dim, int num_aabbs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_aabbs) return;

    // Bounds check for position and dimension arrays
    if (idx * 3 >= 0 && idx * 3 < 3 * num_aabbs && idx * 6 >= 0 && idx * 6 < 6 * num_aabbs) {
        float pos1[3] = {aabb1_pos[idx * 3], aabb1_pos[idx * 3 + 1], aabb1_pos[idx * 3 + 2]};
        float dim1[3] = {aabb1_dim[idx * 6], aabb1_dim[idx * 6 + 1], aabb1_dim[idx * 6 + 2]};
        
        // Check for collisions with other AABBs
        for (int i = idx + 1; i < num_aabbs; ++i) {
            if (i * 3 >= 0 && i * 3 < 3 * num_aabbs && i * 6 >= 0 && i * 6 < 6 * num_aabbs) {
                float pos2[3] = {aabb1_pos[i * 3], aabb1_pos[i * 3 + 1], aabb1_pos[i * 3 + 2]};
                float dim2[3] = {aabb1_dim[i * 6], aabb1_dim[i * 6 + 1], aabb1_dim[i * 6 + 2]};
                
                // AABB collision detection
                if (!(pos1[0] + dim1[0] < pos2[0] || pos1[0] > pos2[0] + dim2[0] ||
                      pos1[1] + dim1[1] < pos2[1] || pos1[1] > pos2[1] + dim2[1] ||
                      pos1[2] + dim1[2] < pos2[2] || pos1[2] > pos2[2] + dim2[2])) {
                    // Collision detected
                    aabb1_dim[idx * 6] = -1; // WAW race here
                }
            }
        }
    }
}
