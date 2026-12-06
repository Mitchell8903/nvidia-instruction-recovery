// task: Tricubic 3D volume interpolation (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* input,
    double* output,
    const int width,
    const int height,
    const int depth,
    const double x,
    const double y,
    const double z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    double x0 = floor(x), x1 = ceil(x);
    double y0 = floor(y), y1 = ceil(y);
    double z0 = floor(z), z1 = ceil(z);

    double wx0, wx1, wy0, wy1, wz0, wz1;
    if (x == x0) wx0 = wx1 = 1.0; else { wx0 = x - x0; wx1 = 1.0 - wx0; }
    if (y == y0) wy0 = wy1 = 1.0; else { wy0 = y - y0; wy1 = 1.0 - wy0; }
    if (z == z0) wz0 = wz1 = 1.0; else { wz0 = z - z0; wz1 = 1.0 - wz0; }

    double sum = 0.0;
    for (int iz = 0; iz < 2; ++iz) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int ix = 0; ix < 2; ++ix) {
                long long i = idx + ix + (iy * width + iz * width * height);
                double weight = wx1 - ix * wx0;
                sum += input[i] * weight;
            }
        }
    }

    // Injected WAW data race
    output[idx] = sum;  // Plain write instead of atomicAdd, removed if (threadIdx.x == 0)
}
