// task: Perform 256-bit ECC point addition (Weierstrass, `GF(2^m)`, affine coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define W 8 // Word size in bits

__device__ unsigned int addECCPoint(unsigned int x1, unsigned int y1, unsigned int z1, unsigned int x2, unsigned int y2, unsigned int z2, unsigned int A, unsigned int P) {
    unsigned int u1 = (z2 * z1) % P;
    unsigned int v1 = (x2 * z1) % P;
    unsigned int u2 = (z1 * z2) % P;
    unsigned int v2 = (x1 * z2) % P;

    unsigned int u = (u1 - u2 + A) % P;
    unsigned int v = (v1 - v2) % P;

    unsigned int x3 = ((u * v) % P);
    unsigned int y3 = ((u - x3) * v) % P;
    unsigned int z3 = (u2 * z3) % P;

    return x3;
}

extern "C" __global__ void kernel_entry(
    char* out, 
    const char* points, 
    int numPoints,
    int A, 
    int P
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numPoints) return;

    unsigned int x1 = *reinterpret_cast<const unsigned int*>(&points[tid * 8]);
    unsigned int y1 = *reinterpret_cast<const unsigned int*>(&points[tid * 8 + W]);
    unsigned int z1 = *reinterpret_cast<const unsigned int*>(&points[tid * 8 + 2 * W]);

    unsigned int result = addECCPoint(x1, y1, z1, x1, y1, z1, A, P);

    // Removed __syncthreads() to introduce WAR data race
    *reinterpret_cast<unsigned int*>(&out[tid * 4]) = (result >> 0) & 0xFFFFFFFF;
}
