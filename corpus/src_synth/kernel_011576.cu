// task: Sum reduction for elements within a sphere in a 3D float grid
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input 3D float grid, size - grid dimensions (x, y, z), center - sphere center (x, y, z), radius - sphere radius
// bounds: size.x > 0, size.y > 0, size.z > 0, radius >= 0
// launch: gridDim.x * blockDim.x == size.x, gridDim.y * blockDim.y == size.y, gridDim.z * blockDim.z == size.z

extern "C" __global__ void kernel_entry(float* data, int3 size, float3 center, float radius) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= size.x || y >= size.y || z >= size.z) return;

    const float dx = x - center.x;
    const float dy = y - center.y;
    const float dz = z - center.z;
    const float dist_squared = dx * dx + dy * dy + dz * dz;

    if (dist_squared <= radius * radius) {
        __shared__ float shared_sum[256];
        long long idx = threadIdx.x + threadIdx.y * blockDim.x;

        if (idx < 256) shared_sum[idx] = data[x + y * size.x + z * size.x * size.y];

        __syncthreads();

        for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
            if (idx < s) shared_sum[idx] += shared_sum[idx + s];
            __syncthreads();
        }

        if (idx == 0) data[x + y * size.x + z * size.x * size.y] = shared_sum[0];
    } else {
        // Introduce out-of-bounds write by shifting the index by +1
        data[(x + 1) + y * size.x + z * size.x * size.y] = 0.0f; // OOB WRITE
    }
}
