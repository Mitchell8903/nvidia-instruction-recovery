// task: Inverse Distance Weighting 2D interpolation with adaptive search radius (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* input - input data points, float* query - query points, float* output - output interpolated values, int width - input grid width, int height - input grid height, float radius - search radius for adaptive interpolation
// bounds: width > 0, height > 0, radius > 0, input and query arrays are at least width * height elements long
// launch: blocksPerGrid = (width + blockDim.x - 1) / blockDim.x; gridDim = (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* input, float* query, float* output, int width, int height, float radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float qx = static_cast<float>(query[2 * x]);
    const float qy = static_cast<float>(query[2 * x + 1]);

    float sum_weight = 0.0f;
    float sum_value = 0.0f;

    for (int i = -static_cast<int>(radius); i <= radius; ++i) {
        for (int j = -static_cast<int>(radius); j <= radius; ++j) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const float dx = qx - static_cast<float>(nx);
                const float dy = qy - static_cast<float>(ny);
                const float distance = dx * dx + dy * dy;
                if (distance > radius * radius) continue;

                const float weight = 1.0f / distance;
                sum_weight += weight;
                sum_value += weight * input[ny * width + nx];
            }
        }
    }

    // Injected WAW data race: non-atomic write to output array
    output[y * width + x] = sum_value / sum_weight;  // Removed atomic operation
}
