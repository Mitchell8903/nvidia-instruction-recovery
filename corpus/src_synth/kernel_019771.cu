// task: Apply a non-linear distortion model to 2D image points (float, radial + tangential).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputPoints: 2D image points (x, y), float array of size 2*n
// bounds: n > 0, valid indices in inputPoints
// launch: gridDim.x * blockDim.x >= n

__device__ float applyDistortion(float x, float y, const float* K) {
    float r2 = x * x + y * y;
    float r4 = r2 * r2;
    float r6 = r4 * r2;

    float fx = x * (1.0f + K[0] * r2 + K[1] * r4 + K[2] * r6);
    float fy = y * (1.0f + K[0] * r2 + K[1] * r4 + K[2] * r6);

    return fx;
}

extern "C" __global__ void kernel_entry(float* outputPoints, const float* inputPoints, const float* K, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = inputPoints[idx * 2];
        float y = inputPoints[idx * 2 + 1];

        if (threadIdx.x % 2 == 0) { // Divergent condition
            float fx = applyDistortion(x, y, K);
            outputPoints[idx * 2] = fx;
        }

        outputPoints[idx * 2 + 1] = y; // tangential distortion not applied

        __syncthreads(); // Barrier inside the divergent if block
    }
}
