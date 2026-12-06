// task: Compute 2D local structural orientation using eigen-decomposition of structure tensor, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A[shared]: input structure tensor (float), B[out]: output orientation angles (float)
// bounds: A is 2x2 per thread, B can be any size with at least as many threads as needed
// launch: grid-stride loop over threads

__device__ float determinant(float a11, float a12, float a21, float a22) {
    return a11 * a22 - a12 * a21;
}

__device__ float trace(float a11, float a12, float a21, float a22) {
    return a11 + a22;
}

__device__ void eigenvalues(float a11, float a12, float a21, float a22, float &lambda1, float &lambda2) {
    float tr = trace(a11, a12, a21, a22);
    float det = determinant(a11, a12, a21, a22);
    lambda1 = (tr + sqrt(tr * tr - 4.0f * det)) / 2.0f;
    lambda2 = (tr - sqrt(tr * tr - 4.0f * det)) / 2.0f;
}

__device__ float atan2_safe(float y, float x) {
    return y == 0.0f && x < 0.0f ? M_PI : atan2(y, x);
}

extern "C" __global__ void kernel_entry(float* A, float* B, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float a11 = A[idx + width * idy];
        float a12 = A[idx + 1 + width * idy];
        float a21 = A[width * idy + idx + 1];
        float a22 = A[width * (idy + 1) + idx];

        float lambda1, lambda2;
        eigenvalues(a11, a12, a21, a22, lambda1, lambda2);

        // Calculate orientation angle
        float angle = atan2_safe(lambda2 - lambda1, 2.0f * a12);
        B[idx + width * idy] = angle;
    }
}
