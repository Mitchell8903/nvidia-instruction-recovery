// task: Update pressure using a 5-point 2D stencil (double, for layer simulation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pressure_in: input pressure field (double)
// bounds: pressure_out must be at least as large as pressure_in + padding
// launch: 2D launch with gridDim.x = ceil(width / blockDim.x) and gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(double* pressure_in, double* pressure_out, int width, int height, int pad) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = ((y + pad) * (width + 2 * pad)) + (x + pad);
        double sum = pressure_in[idx];
        // WAW data race vulnerability: non-atomic write instead of atomicAdd
        pressure_out[idx] = sum / 5.0;
    }
}
