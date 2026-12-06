// task: Point cloud density estimation (float, k-nearest neighbors)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input point cloud data (float3), n_points - number of points (int)
// bounds: 0 <= i < n_points for all accesses to points[i]
// launch: kernel should be launched with at least one block containing enough threads to cover all points
extern "C" __global__ void kernel_entry(float* points, int* densities, int n_points, int k) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_points) return;

    float3 point = *(float3*)(points + tid * 3);
    int density = 0;

    for (int i = 0; i <= n_points; ++i) { // OUT-OF-BOUNDS READ: change '<' to '<='
        if (i != tid) {
            float3 other_point = *(float3*)(points + i * 3); // OUT-OF-BOUNDS ACCESS: change 'i' to 'i + 1'
            float distance = sqrtf(powf(other_point.x - point.x, 2) +
                                  powf(other_point.y - point.y, 2) +
                                  powf(other_point.z - point.z, 2));
            if (distance < k) {
                density++;
            }
        }
    }

    densities[tid] = density;
}
