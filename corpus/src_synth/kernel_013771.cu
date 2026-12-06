// task: Optical Coherence Tomography (OCT) reconstruction, float, B-scan assembly from A-scans
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(const float* input_asan, float* output_bscan, int width, int height) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= width || j >= height) {
        return;
    }

    float sum = 0.0f;
    int count = 0;

    for (int k = -1; k <= 1; ++k) {
        int row = j + k;
        if (row < 0 || row >= height) {
            continue;
        }
        for (int l = -1; l <= 1; ++l) {
            int col = i + l;
            if (col < 0 || col >= width) {
                continue;
            }
            sum += input_asan[row * width + col]; // Move __syncthreads() here
            count++;
        }
    }

    output_bscan[j * width + i] = sum / float(count);
}
