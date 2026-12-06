// task: Zero-mean NCC patch matching (float, 9x9 patch)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, float*
// bounds: input is at least 9x9 elements in size
// launch: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height

__device__ float ncc(const float* patch1, const float* patch2) {
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum1squared = 0.0f;
    float sum2squared = 0.0f;
    float sum12 = 0.0f;

    for (int i = -4; i <= 4; ++i) {
        for (int j = -4; j <= 4; ++j) {
            int idx1 = __ldg(patch1 + 9 * (i + 4) + (j + 4));
            int idx2 = __ldg(patch2 + 9 * (i + 4) + (j + 4));
            sum1 += __ldg(&patch1[idx1]);
            sum2 += __ldg(&patch2[idx2]);
            float v1 = __ldg(&patch1[idx1]);
            float v2 = __ldg(&patch2[idx2]);
            sum1squared += v1 * v1;
            sum2squared += v2 * v2;
            sum12 += v1 * v2;
        }
    }

    float mean1 = sum1 / 81.0f;
    float mean2 = sum2 / 81.0f;
    float var1 = sum1squared / 81.0f - mean1 * mean1;
    float var2 = sum2squared / 81.0f - mean2 * mean2;
    float covar = sum12 / 81.0f - mean1 * mean2;

    return covar / (sqrtf(var1) * sqrtf(var2));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 8 && y < height - 8) {
        float patch1[81];
        float patch2[81];

        for (int i = -4; i <= 4; ++i) {
            for (int j = -4; j <= 4; ++j) {
                int idx = __ldg(input + (y + i) * width + (x + j));
                patch1[i * 9 + j] = __ldg(&input[idx]);
                // Out-of-bounds read: shift index by +1
                patch2[80 - (i * 9 + j + 1)] = __ldg(&output[idx]); // Vulnerable line
            }
        }

        float ncc_value = ncc(patch1, patch2);
        output[(y + 4) * width + (x + 4)] = ncc_value;
    }
}
