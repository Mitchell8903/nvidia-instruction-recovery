// task: Batched point addition for Weierstrass curve over GF(p) with specific shared memory caching for operands.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p (prime), x1, y1, x2, y2 (points on the Weierstrass curve), resultX, resultY (output)
// bounds: p > 0, points on the curve, result pointers not aliased with input
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(const int p, const char* x1, const char* y1, const char* x2, const char* y2, char* resultX, char* resultY) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p) return;

    __shared__ char s_x1[256], s_y1[256], s_x2[256], s_y2[256];
    s_x1[threadIdx.x] = x1[idx];
    s_y1[threadIdx.x] = y1[idx];
    s_x2[threadIdx.x] = x2[idx];
    s_y2[threadIdx.x] = y2[idx];

    char rX, rY;
    // Weierstrass curve addition formula over GF(p)
    rX = (s_x1[idx] + s_x2[idx]) % p;
    rY = (s_y1[idx] + s_y2[idx]) % p;

    __syncthreads();  // Move the synchronization barrier here

    resultX[idx] = rX;
    resultY[idx] = rY;
}
