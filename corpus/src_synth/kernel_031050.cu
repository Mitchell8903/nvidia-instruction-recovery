// task: Compute texture attribute (gray-level co-occurrence matrix GLCM) features 2D, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputImage: 2D input image data (float)
//        outputMatrix: Output GLCM matrix data (float)
// bounds: inputImage has dimensions width x height
// launch: grid-stride loop, single block

__device__ float calcDistance(float v1, float v2) {
    return fabs(v1 - v2);
}

extern "C" __global__ void kernel_entry(const float* inputImage, float* outputMatrix, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        float glcm[256][256] = {0.0f};
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int newRow = row + i;
                int newCol = col + j;
                if (newRow >= 0 && newRow < height && newCol >= 0 && newCol < width) {
                    float distance = calcDistance(inputImage[row * width + col], inputImage[newRow * width + newCol]);
                    int index = static_cast<int>(distance * 256);
                    glcm[index][index] += 1.0f;
                }
            }
        }

        // Removed __syncthreads()

        for (int i = 0; i < 256; ++i) {
            atomicAdd(&outputMatrix[row * width + col], glcm[i][i]);
        }
    }
}
