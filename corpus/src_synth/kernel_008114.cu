// task: Compute alpha blending (C=alpha*A + (1-alpha)*B) for RGBA float images
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input image 1, B - input image 2, C - output image, width - image width, height - image height, alpha - blending factor (0-1)
// bounds: Width and height must be positive integers.
// launch: Grid-stride loop over the image pixels with 32 threads per block in both dimensions.

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int width, int height, float alpha) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int idxA = idx + idy * width;
        const int idxB = idx + idy * width;
        const int idxC = idx + idy * width;

        C[idxC] = alpha * A[idxA] + (1.0f - alpha) * B[idxB];
    }
}
