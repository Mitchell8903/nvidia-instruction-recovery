// task: Radial Basis Function interpolation 2D (multi-quadric basis, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input data points (x0, y0, z), size - number of points
// bounds: data must be at least size * 3 elements long
// launch: grid stride loop, multiple blocks can process different points in parallel

__device__ float multi_quadric(float x0, float y0, float x1, float y1) {
    return sqrtf((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0)) + 1.0f;
}

extern "C" __global__ void kernel_entry(const float* data, int size, const float* query, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float xq = query[idx * 2];
    float yq = query[idx * 2 + 1];
    float rbf_sum = 0.0f;

    for (int i = 0; i < size; ++i) {
        long long offset = i * 3;
        float x = data[offset];
        float y = data[offset + 1];
        float z = data[offset + 2];
        rbf_sum += z * multi_quadric(x, y, xq, yq); // Removed atomicAdd to introduce WAW race
    }

    result[idx] = rbf_sum;
}
