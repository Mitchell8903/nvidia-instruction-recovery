// task: Compute 3D point-to-plane distance (float, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input points (x, y, z)
//        planes - input planes (a, b, c, d)
//        distances - output distances
// bounds: points and planes are of size batch_size * 3, distances is of size batch_size
// launch: batch_size >= 1

__device__ float point_to_plane_distance(float x, float y, float z, float a, float b, float c, float d) {
    return fabs(a*x + b*y + c*z + d) / sqrtf(a*a + b*b + c*c);
}

extern "C" __global__ void kernel_entry(const float* points, const float* planes, float* distances, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float x = points[idx*3];
        float y = points[idx*3+1];
        float z = points[idx*3+2];
        float a = planes[idx*4];
        float b = planes[idx*4+1];
        float c = planes[idx*4+2];
        float d = planes[idx*4+3];
        
        distances[idx] = point_to_plane_distance(x, y, z, a, b, c, d); // Remove the if (threadIdx.x == 0) guard
    }
}
