// task: Normalized Cross-Correlation (NCC) (float, using integral images)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float ncc_value(float *A, float *B, int width, int height, int kernelWidth, int kernelHeight, long long A_offset, long long B_offset) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sumA = 0.0f, sumB = 0.0f, sumAA = 0.0f, sumBB = 0.0f, sumAB = 0.0f;
        for (int ky = 0; ky < kernelHeight; ++ky) {
            for (int kx = 0; kx < kernelWidth; ++kx) {
                int ax = x + kx - kernelWidth / 2;
                int ay = y + ky - kernelHeight / 2;

                if (ax >= 0 && ax < width && ay >= 0 && ay < height) {
                    float a = A[A_offset + (ay * width + ax)];
                    float b = B[B_offset + (ay * width + ax)];

                    sumA += a;
                    sumB += b;
                    sumAA += a * a;
                    sumBB += b * b;
                    sumAB += a * b;
                }
            }
        }

        float ncc = ((sumAB - sumA * sumB / kernelWidth / kernelHeight) /
                     (sqrt(sumAA / kernelWidth / kernelHeight - sumA * sumA / kernelWidth / kernelHeight) *
                      sqrt(sumBB / kernelWidth / kernelHeight - sumB * sumB / kernelWidth / kernelHeight)));
        return ncc;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float *A, float *B, float *output, int width, int height, int kernelWidth, int kernelHeight) {
    long long A_offset = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x;
    long long B_offset = blockIdx.y * blockDim.y * width + blockIdx.x * blockDim.x;

    // Inject out-of-bounds write
    output[A_offset + 1] = ncc_value(A, B, width, height, kernelWidth, kernelHeight, A_offset, B_offset);
}
