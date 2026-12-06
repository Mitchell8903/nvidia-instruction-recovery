// task: Batched 2D point set within bounding box test (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   points: pointer to batch of 2D points, each point is a float[2], batch_size: number of points in the batch, bounds: float[4] where bounds[0] and bounds[1] are the min and max x values, bounds[2] and bounds[3] are the min and max y values
// bounds: batch_size > 0, points is not null, bounds is not null, points[i] is within bounds for all i
// launch: grid.x >= (batch_size + blockDim.x - 1) / blockDim.x

__device__ bool is_point_in_bounds(float x, float y, const float* bounds) {
    return x >= bounds[0] && x <= bounds[1] && y >= bounds[2] && y <= bounds[3];
}

extern "C" __global__ void kernel_entry(float* points, int batch_size, const float* bounds, char* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float x = points[idx * 2];
        float y = points[idx * 2 + 1];
        results[idx] = is_point_in_bounds(x, y, bounds);
    }
}
