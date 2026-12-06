// task: Update `half` precision triangle adjacency flags after point insertion
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void update_adjacency_flags(float* points, char* adjacency_flags, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float px = points[idx * 3];
    float py = points[idx * 3 + 1];
    float pz = points[idx * 3 + 2];

    for (int i = 0; i <= num_points; ++i) { // Change to "i <= num_points"
        if (i == idx) continue;
        float qx = points[i * 3]; // No change
        float qy = points[i * 3 + 1]; // No change
        float qz = points[i * 3 + 2]; // No change

        float dx = px - qx; // No change
        float dy = py - qy; // No change
        float dz = pz - qz; // No change

        if (dx * dx + dy * dy + dz * dz < 0.0001f) {
            adjacency_flags[idx] |= 1 << i;
            adjacency_flags[i] |= 1 << idx;
        }
    }
}

extern "C" __global__ void kernel_entry(float* points, char* adjacency_flags, int num_points) {
    update_adjacency_flags(points, adjacency_flags, num_points);
}
