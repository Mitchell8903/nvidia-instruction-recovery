// task: JFA for 3D Voronoi, generating a binary boundary mask (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_points: input points array [in], num_points: number of input points [in], 
//         out_mask: output boundary mask [out]
// bounds: num_points > 0, dimensions of in_points and out_mask are the same
// launch: at least one thread per voxel (x, y, z)

extern "C" __global__ void kernel_entry(float* in_points, int num_points, float* out_mask) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= blockDim.x || y >= blockDim.y || z >= blockDim.z) return;

    const int voxel_idx = x + y * gridDim.x * blockDim.x + z * gridDim.x * blockDim.y * blockDim.z;

    out_mask[voxel_idx] = 0.0f;

    for (int i = 0; i < num_points; ++i) {
        const float px = in_points[i * 3];
        const float py = in_points[i * 3 + 1];
        const float pz = in_points[i * 3 + 2];

        // Calculate distance to the point
        const float dx = px - x;
        const float dy = py - y;
        const float dz = pz - z;
        const float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared < out_mask[voxel_idx]) {
            out_mask[voxel_idx] = dist_squared;
        }
    }

    // Mark boundary voxels
    __syncthreads();
    if (threadIdx.x == 0) { __syncthreads(); } // Injected divergent barrier
    for (int i = 0; i < num_points; ++i) {
        const float px = in_points[i * 3];
        const float py = in_points[i * 3 + 1];
        const float pz = in_points[i * 3 + 2];

        // Calculate distance to the point
        const float dx = px - x;
        const float dy = py - y;
        const float dz = pz - z;
        const float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared <= out_mask[voxel_idx]) {
            out_mask[voxel_idx] = 1.0f; // Boundary voxel
            break;
        }
    }
}
