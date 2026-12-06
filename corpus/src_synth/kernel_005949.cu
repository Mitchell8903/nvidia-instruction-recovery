// task: Batched elliptic curve point Jacobian to affine coordinate conversion.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X[0], Y[1], Z[2] - Input coordinates (X, Y, Z)
// bounds: Grid stride loop, block size 1x1x1
// launch: Each thread processes one point

__device__ void jacobianToAffine(float& x, float& y, float& z) {
    if (z != 0.0f) {
        float invZ = 1.0f / z;
        x *= invZ;
        y *= invZ;
        z *= invZ * invZ;
    } else {
        x = y = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* X, float* Y, float* Z, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints) {
        jacobianToAffine(X[idx], Y[idx], Z[idx]);
    }
}
