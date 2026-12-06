// task: Newton's method for systems of 2 complex float equations
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float2 *z, float2 *c, int *iterations, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;

    float2 z_val = make_float2(z[idx].x, z[idx].y);
    float2 c_val = make_float2(c[idx].x, c[idx].y);

    int iter = 0;
    while (iter < 256 && hypotf(z_val.x, z_val.y) <= 2.0f) {
        float2 tmp = make_float2(z_val.x * z_val.x - z_val.y * z_val.y + c_val.x,
                                2.0f * z_val.x * z_val.y + c_val.y);
        z_val = tmp;
        iter++;
    }

    // Inject WAW data race by removing the atomic add
    iterations[idx] = iter;  // WAW race here: multiple threads may write to the same index
}
