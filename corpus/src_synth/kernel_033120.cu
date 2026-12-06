// task: Perform 521-bit ECC scalar multiplication `k*P` (double-and-add, affine coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   k - scalar multiplier, P - point on elliptic curve, q - order of the curve
// bounds: k and q are positive integers, P is a valid point on the elliptic curve
// launch: grid size must be at least (q+255)/256, block size can be any power of 2 up to 1024

extern "C" __global__ void kernel_entry(const unsigned char* k, const float2* P, const unsigned int q, float2* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= q) return;

    unsigned int scalar = k[idx];
    float2 point = P[idx];

    float2 result_point = make_float2(0.0f, 1.0f); // Identity element for elliptic curve addition

    while (scalar > 0) {
        if (scalar & 1) {
            result_point.x = (result_point.y * point.x - result_point.x * point.y) / 2;
            result_point.y = (result_point.x * point.x + result_point.y * point.y - q) / 2;
        }
        scalar >>= 1;
        // Removed __syncthreads()
        point.x = (point.y * point.x - point.x * point.y) / 2;
        point.y = (point.x * point.x + point.y * point.y - q) / 2;
    }

    result[idx] = make_float2(result_point.x, result_point.y);
}
