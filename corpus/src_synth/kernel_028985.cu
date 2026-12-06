// task: Query 2D R-tree for points within bounding box (float, batched)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *points - array of points [x1, y1, x2, y2, ...]
//        int *indices - output indices of points within bounding box
//        int *bounds - input bounds [x_min, y_min, x_max, y_max]
//        int point_count - number of points in the points array
//        int index_size - size of the indices array
// bounds: point_count > 0, index_size >= point_count
// launch: gridDim.x * blockDim.x <= point_count

extern "C" __global__ void kernel_entry(float *points, int *indices, int *bounds, int point_count, int index_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= point_count) return;

    float x_min = bounds[0];
    float y_min = bounds[1];
    float x_max = bounds[2];
    float y_max = bounds[3];

    float x = points[tid * 4];
    float y = points[tid * 4 + 1];
    float x1 = points[tid * 4 + 2];
    float y1 = points[tid * 4 + 3];

    if (x >= x_min && x <= x_max && y >= y_min && y <= y_max) {
        indices[tid] = tid; // WAR race here
    } else if (x1 >= x_min && x1 <= x_max && y1 >= y_min && y1 <= y_max) {
        indices[tid + point_count] = tid;
    }
}
