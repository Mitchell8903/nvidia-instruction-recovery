// task: Perform 256-bit ECC point scalar multiplication `k*P` (secp256k1, affine coordinates, `__shfl_sync` for point coords)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   k - scalar to multiply, P.x, P.y - point coordinates
// bounds: k and P coordinates are valid secp256k1 points
// launch: 32x32 grid with 1 thread per element

extern "C" __global__ void kernel_entry(const int *k, const float2 *P, float2 *Q) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int scalar = k[idx];
    float2 point = P[idx];

    float2 result = {0.0f, 0.0f};
    bool done = false;

    while (!done) {
        if (scalar % 2 != 0) {
            result.x += point.x;
            result.y += point.y;
            __syncthreads();
            for (int i = 1; i <= blockDim.x; ++i) { // Change from < to <=
                float2 sharedPoint = {__shfl_sync(0xFFFFFFFF, point.x, i), __shfl_sync(0xFFFFFFFF, point.y, i)};
                if (sharedPoint.x != 0.0f && sharedPoint.y != 0.0f) {
                    result.x += sharedPoint.x;
                    result.y += sharedPoint.y;
                }
            }
        }

        scalar >>= 1;
        __syncthreads();
        if (scalar != 0) {
            point.x = -point.x; // Point negation
            point.y = -point.y;
        } else {
            done = true;
        }
    }

    Q[idx] = result;
}
