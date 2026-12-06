// task: Float 2D Normalized Cross-Correlation (NCC)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__device__ float norm(float* arr, int size) {
    return sqrt(dotProduct(arr, arr, size));
}

extern "C" __global__ void kernel_entry(
    float* input1, 
    float* input2, 
    float* output, 
    int width, 
    int height, 
    int pad
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx1 = (y + pad) * (width + 2 * pad) + (x + pad);
        long long idx2 = (y + pad) * (width + 2 * pad) + (x + pad);

        float mean1 = dotProduct(input1 + idx1, input1 + idx1, width * height) / (width * height);
        float mean2 = dotProduct(input2 + idx2, input2 + idx2, width * height) / (width * height);

        float var1 = 0.0f;
        float var2 = 0.0f;
        for (int i = -pad; i <= pad; ++i) {
            for (int j = -pad; j <= pad; ++j) {
                int idx1_n = idx1 + (i * (width + 2 * pad)) + j;
                int idx2_n = idx2 + (i * (width + 2 * pad)) + j;

                var1 += pow(input1[idx1_n] - mean1, 2);
                var2 += pow(input2[idx2_n] - mean2, 2);
            }
        }

        var1 /= width * height;
        var2 /= width * height;

        float cov = 0.0f;
        for (int i = -pad; i <= pad; ++i) {
            for (int j = -pad; j <= pad; ++j) {
                int idx1_n = idx1 + (i * (width + 2 * pad)) + j;
                int idx2_n = idx2 + (i * (width + 2 * pad)) + j;

                cov += (input1[idx1_n] - mean1) * (input2[idx2_n] - mean2);
            }
        }

        cov /= width * height;

        float ncc = (cov / sqrt(var1 * var2));
        output[y * width + x] = ncc;
    }
}
