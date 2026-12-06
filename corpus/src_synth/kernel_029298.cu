// task: Compute the point cloud hull vertices (float3, similar to convex hull, for non-convex shapes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* points,
    int* hull_indices,
    float* plane_equations,
    int point_count,
    int max_hull_size) {

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (thread_id >= max_hull_size) return;

    for (int i = thread_id; i < point_count; i += stride) {
        float3 point = {points[i * 3], points[i * 3 + 1], points[i * 3 + 2]};
        bool inside = true;
        for (int j = 0; j < max_hull_size; ++j) {
            int index = hull_indices[j];
            float3 hull_point = {points[index * 3], points[index * 3 + 1], points[index * 3 + 2]};
            float plane[4] = {plane_equations[j * 4], plane_equations[j * 4 + 1], plane_equations[j * 4 + 2], plane_equations[j * 4 + 3]};
            float dist = (point.x - plane[0]) * plane[1] + (point.y - plane[2]) * plane[3] + (point.z - plane[4]) * plane[5] + plane[6];
            if (dist < 0) {
                inside = false;
                break;
            }
        }
        if (inside) {
            hull_indices[max_hull_size] = i;
            __syncthreads();
            for (int k = max_hull_size - 1; k > threadIdx.x; --k) { // Divergent thread here
                if (hull_indices[k] < i) {
                    break;
                } else {
                    hull_indices[k + 1] = hull_indices[k];
                }
            }
            __syncthreads();
            hull_indices[0] = i;
        }
    }
}
