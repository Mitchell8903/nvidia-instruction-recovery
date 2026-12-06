// task: Sample sky dome light source (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sky_dome: output float array, size = width * height
// bounds: width > 0, height > 0
// launch: grid-stride loop with blockIdx.x and threadIdx.x

extern "C" __global__ void kernel_entry(float* sky_dome, int width, int height) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(width) * height) {
        int row = static_cast<int>(idx / width);
        int col = static_cast<int>(idx % width);

        // Sample sky dome light source
        float x = 2.0f * static_cast<float>(col) / (static_cast<float>(width) - 1.0f) - 1.0f;
        float y = 2.0f * static_cast<float>(row) / (static_cast<float>(height) - 1.0f) - 1.0f;
        float z = sqrt(1.0f - x * x - y * y);
        sky_dome[idx] = max(z, 0.0f); // Clamp to positive values
    }
}
