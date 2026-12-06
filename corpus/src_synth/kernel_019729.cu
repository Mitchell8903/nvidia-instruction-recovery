// task: Compute the depth of a 3D point relative to a camera (double, _in_place_ update).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ double distance(double* point, double* camera_pos) {
    double dx = point[0] - camera_pos[0];
    double dy = point[1] - camera_pos[1];
    double dz = point[2] - camera_pos[2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

extern "C" __global__ void kernel_entry(double* points, double* depth_out, double* camera_pos, double* camera_dir) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        double point[3] = {points[idx * 3], points[idx * 3 + 1], points[idx * 3 + 2]};
        depth_out[idx] = distance(point, camera_pos); // Removed __syncthreads()
    }
}
