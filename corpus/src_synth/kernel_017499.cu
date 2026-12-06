// task: Compute N 3D point distances to a plane (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* points, 
    int num_points,
    float A, float B, float C, float D,
    float* distances) {

    long long point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= num_points) return;

    float x = points[point_id * 3];
    float y = points[point_id * 3 + 1];
    float z = points[point_id * 3 + 2];

    distances[point_id] = fabs(A * x + B * y + C * z + D) / sqrtf(A * A + B * B + C * C);
}
