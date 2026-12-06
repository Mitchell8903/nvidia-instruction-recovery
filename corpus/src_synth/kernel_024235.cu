// task: B-spline 2D image interpolation (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_image: input 2D image data, width: image width, height: image height, x: interpolation x coordinate, y: interpolation y coordinate, out_value: output interpolated value
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop with bounds checks

extern "C" __global__ void kernel_entry(double* src_image, int width, int height, double x, double y, double& out_value) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int ix = int(x);
    const int iy = int(y);
    const double fx = x - ix;
    const double fy = y - iy;

    const double u0 = fx < 1.5 ? 1.0 - abs(fx - 0.5) : 0.0;
    const double v0 = fy < 1.5 ? 1.0 - abs(fy - 0.5) : 0.0;

    // Inject WAW data race by removing atomicAdd and conditional guard
    out_value = (
        src_image[(iy + 0) * width + ix + 0] * u0 * v0 +
        src_image[(iy + 1) * width + ix + 0] * u0 * (1.0 - v0) +
        src_image[(iy + 0) * width + ix + 1] * (1.0 - u0) * v0 +
        src_image[(iy + 1) * width + ix + 1] * (1.0 - u0) * (1.0 - v0)
    );
}
