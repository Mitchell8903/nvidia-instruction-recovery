// task: Compute 3D curvature attribute (Gaussian), single precision
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data(float*): Input 3D data, size [x_size * y_size * z_size]
// bounds: x_size > 0, y_size > 0, z_size > 0
// launch: Grid stride loop with bounds checking

__device__ float gaussian_curvature(const float& h1, const float& h2, const float& h3, const float& h4) {
    return (h1 * h3 - h2 * h2);
}

extern "C" __global__ void kernel_entry(float* out_data, float* in_data, int x_size, int y_size, int z_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= x_size * y_size * z_size) return;

    int x = idx % x_size;
    int y = (idx / x_size) % y_size;
    int z = idx / (x_size * y_size);

    // Compute neighbors
    float h1 = (x > 0 && x < x_size - 1 && y > 0 && y < y_size - 1 && z > 0 && z < z_size - 1) ? in_data[(z - 1) * x_size * y_size + y * x_size + x] : 0.0f;
    float h2 = (x > 0 && x < x_size - 1 && y > 0 && y < y_size - 1 && z > 0 && z < z_size - 1) ? in_data[(z + 1) * x_size * y_size + y * x_size + x] : 0.0f;
    float h3 = (x > 0 && x < x_size - 1 && y > 0 && y < y_size - 1 && z > 0 && z < z_size - 1) ? in_data[z * x_size * y_size + (y - 1) * x_size + x] : 0.0f;
    float h4 = (x > 0 && x < x_size - 1 && y > 0 && y < y_size - 1 && z > 0 && z < z_size - 1) ? in_data[z * x_size * y_size + (y + 1) * x_size + x] : 0.0f;

    // Compute Gaussian curvature
    float curvature = gaussian_curvature(h1, h2, h3, h4);

    out_data[idx] = curvature;
}
