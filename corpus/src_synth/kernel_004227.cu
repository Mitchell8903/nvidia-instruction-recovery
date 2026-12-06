// task: Graph property calculation: density calculation (float density)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float value = input[idx];

    // Calculate density
    float density = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) continue;

            long long nidx = static_cast<long long>(ny) * width + nx;
            density += input[nidx];
        }
    }

    density /= 9.0f; // Average over 3x3 neighborhood

    output[idx] = x % 2 == 0 ? density : -density; // Injected line
}
