// task: Compute AABB overlap pairs using sweep and prune (float axes, int body_indices)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   bounds_min: [x, y, z] of AABB min corners, bounds_max: [x, y, z] of AABB max corners, body_indices: indices of bodies, num_bodies: number of bodies
// bounds: bounds_min and bounds_max are valid for all inputs, body_indices is a pointer to an array of int with at least num_bodies elements
// launch: 1D grid with block size 256

extern "C" __global__ void kernel_entry(const float* bounds_min, const float* bounds_max, const int* body_indices, int* overlap_pairs, int num_bodies) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_bodies) return;

    int index1 = body_indices[tid];
    float min1[3] = {bounds_min[index1 * 6], bounds_min[index1 * 6 + 1], bounds_min[index1 * 6 + 2]};
    float max1[3] = {bounds_max[index1 * 6], bounds_max[index1 * 6 + 1], bounds_max[index1 * 6 + 2]};

    for (int index2 = tid + 1; index2 <= num_bodies; ++index2) {
        int offset2 = index2 * 6;
        float min2[3] = {bounds_min[offset2], bounds_min[offset2 + 1], bounds_min[offset2 + 2]};
        float max2[3] = {bounds_max[offset2], bounds_max[offset2 + 1], bounds_max[offset2 + 2]};

        bool overlap = true;
        for (int i = 0; i < 3; ++i) {
            if (max1[i] < min2[i] || max2[i] < min1[i]) {
                overlap = false;
                break;
            }
        }

        if (overlap) {
            int* pair = &overlap_pairs[tid * num_bodies + index2];
            pair[0] = index1;
            pair[1] = index2;
        }
    }
}
