// task: Compute Sum of Squared Differences (SSD) for template matching (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src1: pointer to the first image data in global memory
//         src2: pointer to the second image data in global memory
//         width: width of the images
//         height: height of the images
//         patchWidth: width of the patch for template matching
//         patchHeight: height of the patch for template matching
// bounds: width, height, patchWidth, patchHeight are positive integers
// launch: gridDim.x == (width - patchWidth + 1), gridDim.y == (height - patchHeight + 1)
extern "C" __global__ void kernel_entry(float* src1, float* src2, int width, int height, int patchWidth, int patchHeight, float* output) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height - patchHeight + 1 || col >= width - patchWidth + 1) {
        return;
    }

    float sumSquaredDiff = 0.0f;

    for (int i = 0; i < patchHeight; ++i) {
        for (int j = 0; j < patchWidth; ++j) {
            const long long idx1 = (row + i) * width + col + j;
            const long long idx2 = (row + i) * width + col + j;
            sumSquaredDiff += (src1[idx1] - src2[idx2]) * (src1[idx1] - src2[idx2]);
        }
    }

    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence

    output[row * (width - patchWidth + 1) + col] = sumSquaredDiff;
}
