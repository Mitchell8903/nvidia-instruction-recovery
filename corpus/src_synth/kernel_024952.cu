// task: K-Means: Update centroid means for a specific cluster using atomic operations
// injection_type: safe

// args:   counts[0]: num_points, points[1]: point_coords, cluster_index[2]: cluster_id, new_centroid[3]: new_centroid_coords
// bounds: num_points > 0, point_coords is valid for [0, num_points*dim), cluster_id < K, new_centroid_coords is valid for [0, dim)
// launch: gridDim.x = (num_points + blockDim.x - 1) / blockDim.x, blockDim.x = preferred block size

#include <cuda_runtime.h>

__device__ void updateCentroid(int point_index, const float* points, int cluster_id, float* new_centroid, int dim) {
    for (int d = 0; d < dim; ++d) {
        atomicAdd(new_centroid + d, points[point_index * dim + d]);
    }
}

extern "C" __global__ void kernel_entry(int num_points, const float* points, int cluster_id, float* new_centroid, int dim) {
    const int point_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_index < num_points && cluster_id == gridDim.y) {
        updateCentroid(point_index, points, cluster_id, new_centroid, dim);
    }
}
