// task: Range query for 2D points (float, within rectangle, brute force)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input 2D points array
// bounds: points is a 2D array of float with shape (n_points, 2)
// launch: n_points must be divisible by block size; grid size can vary

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* points, int n_points, float x_min, float x_max, float y_min, float y_max, float** results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_points) {
        return;
    }

    const float* point = &points[idx * 2];
    float x = point[0];
    float y = point[1];

    if (x < x_min || x > x_max || y < y_min || y > y_max) {
        return;
    }

    results[idx] = const_cast<float*>(&x);
}
