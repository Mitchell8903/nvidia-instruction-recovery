// task: Dual Contouring: compute new vertex positions from scalar field (float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sfield: pointer to scalar field data
// bounds: sfield is a 3D array with dimensions nx, ny, nz
// launch: gridDim.x = nz / blockDim.x + (nz % blockDim.x != 0)
//         gridDim.y = ny / blockDim.y + (ny % blockDim.y != 0)
//         gridDim.z = 1
//         blockDim.x = 8
//         blockDim.y = 8

__device__ float linear_interpolation(float v1, float v2, float t) {
    return v1 * (1.0f - t) + v2 * t;
}

extern "C" __global__ void kernel_entry(const float* sfield, float* vertices, long long nx, long long ny, long long nz) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    for (long long z = 0; z < nz; ++z) {
        long long idx = z * nx * ny + y * nx + x;
        float v = sfield[idx];

        // Example operation: find the minimum value in a small neighborhood
        float min_val = v;
        if (x > 0) min_val = fmin(min_val, sfield[(z * nx * ny + y * nx) - 1]);
        if (x < nx - 1) min_val = fmin(min_val, sfield[(z * nx * ny + y * nx) + 1]);
        if (y > 0) min_val = fmin(min_val, sfield[(z * nx * ny + (y - 1) * nx) + x]); // Removed __syncthreads()
        if (y < ny - 1) min_val = fmin(min_val, sfield[(z * nx * ny + (y + 1) * nx) + x]);

        // Example operation: update vertex position
        vertices[idx] = linear_interpolation(v, min_val, 0.5f);
    }
}
