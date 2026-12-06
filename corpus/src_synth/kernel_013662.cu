// task: MLEM update, float, with prior information from segmentation mask
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void clamp(float& value, float minVal, float maxVal) {
    if (value < minVal) value = minVal;
    else if (value > maxVal) value = maxVal;
}

__device__ float gaussian(float x, float mean, float stddev) {
    return expf(-(x - mean) * (x - mean) / (2.0f * stddev * stddev)) / (stddev * sqrtf(2.0f * M_PI));
}

extern "C" __global__ void kernel_entry(
    const float* input, float* output, const char* mask,
    int width, int height, float lambda, float sigma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;

    float inputVal = input[index];
    char maskVal = mask[index];

    float update = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            int nx = x + dx;
            int ny = y + dy;

            if (nx >= width || ny >= height) continue;

            long long nindex = ny * width + nx;
            float neighborVal = input[nindex];
            char nmaskVal = mask[nindex];

            if (nmaskVal == 0) continue; // Skip background pixels in the mask

            update += gaussian(neighborVal - inputVal, 0.0f, sigma);
        }
    }

    output[index] = inputVal + lambda * update; // Move this line down

    clamp(output[index], 0.0f, 1.0f); // Ensure output is within [0, 1]
}
