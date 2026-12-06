// task: Query 3D Octree for points within bounding box (float, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   query_box_min: min corner of the query bounding box [4]
//         query_box_max: max corner of the query bounding box [4]
//         points:      input array of point coordinates [N*3]
//         out_indices: output array to store indices of points within the bounding box [M]
// bounds: N > 0, M <= N
// launch: grid-stride loop over points
extern "C" __global__ void kernel_entry(
    const float *query_box_min,
    const float *query_box_max,
    const float *points,
    int *out_indices,
    const int num_points)
{
    const long long point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_idx >= num_points) {
        return;
    }

    const float x = points[point_idx * 3];
    const float y = points[point_idx * 3 + 1];
    const float z = points[point_idx * 3 + 2];

    if (x >= query_box_min[0] && x <= query_box_max[0] &&
        y >= query_box_min[1] && y <= query_box_max[1] &&
        z >= query_box_min[2] && z <= query_box_max[2]) {
        out_indices[threadIdx.x] = point_idx;
    } else {
        out_indices[threadIdx.x] = -1; // indicate not found
    }

    __syncthreads(); // ensure writes are visible to all threads
}
