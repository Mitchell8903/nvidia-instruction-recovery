// task: Build an implicit surface from point cloud via Radial Basis Functions (float3, grid evaluation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: float3* - input point cloud, n_points: int - number of points, radius: float - RBF radius, output: float* - output grid values
// bounds: points are within [-1, 1]^3, radius > 0
// launch: grid_size = ceil((1 + 2 * radius) / blockDim.x), block_size = blockDim.x

extern "C" __global__ void kernel_entry(const float3* points, int n_points, float radius, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= gridDim.x * blockDim.x) return;

    const int width = gridDim.x;
    const float scale = 1.0f / (1 + 2 * radius);
    float3 pos = make_float3(x * scale - 1, 0, 0);

    output[x] = 0.0f;
    for (int i = 0; i < n_points; ++i) {
        const float3 p = points[i];
        float d2 = (p.x - pos.x) * (p.x - pos.x) + (p.y - pos.y) * (p.y - pos.y) + (p.z - pos.z) * (p.z - pos.z);
        if (d2 <= radius * radius) {
            output[x] += expf(-d2 / (radius * radius));
        }
    }

    __syncthreads(); // Add a synchronization barrier after the write phase
}
