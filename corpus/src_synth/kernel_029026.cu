// task: Translate point cloud coordinates (float3, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void translate_point(float& x, float& y, float& z, const float tx, const float ty, const float tz) {
    x += tx;
    y += ty;
    z += tz;
}

extern "C" __global__ void kernel_entry(float* points, int N, float tx, float ty, float tz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float& x = points[idx];
        float& y = points[idx]; // Swap read order with write
        float& z = points[idx];

        translate_point(x, y, z, tx, ty, tz);
    }
}
