// task: Perform a global alignment of multiple point clouds using a common feature set (float3, graph-based optimization)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cloud1: pointer to first point cloud
// bounds: cloud1 is not null and has size >= num_points
// launch: grid-stride loop over num_points, block_size <= 256

extern "C" __global__ void kernel_entry(float3* cloud1, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_points) { // Change this line to introduce OOB write
        float x = cloud1[idx].x;
        float y = cloud1[idx].y;
        float z = cloud1[idx].z;

        // Perform alignment operations here
        // Example: normalize the point
        float norm = sqrtf(x * x + y * y + z * z);
        if (norm > 0.0f) {
            cloud1[idx].x = x / norm;
            cloud1[idx].y = y / norm;
            cloud1[idx].z = z / norm;
        }
    }
}
