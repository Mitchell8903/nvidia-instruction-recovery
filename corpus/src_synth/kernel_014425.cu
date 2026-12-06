// task: 2D CWT using generalized Morse wavelet (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const int width, const int height, const float a, const float mu) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float result = 0.0f;
    for (int i = -width; i <= width; ++i) {
        for (int j = -height; j <= height; ++j) {
            const int idx = (y + j) * width + x + i;
            if (idx < 0 || idx >= width * height) continue;

            const float dx = i;
            const float dy = j;
            const float distance = sqrt(dx * dx + dy * dy);
            const float exp_term = -pow(distance / a, mu);
            const float wavelet_value = sin(distance * sqrt(2.0f * log(2.0f))) * exp_term;

            // Introduce WAR data race by removing __syncthreads()
            output[y * width + x] += input[idx] * wavelet_value; // Reordered read and write
        }
    }

    output[y * width + x] = result;
}
