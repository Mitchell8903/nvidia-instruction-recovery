// task: Sort points by Morton code (float to uint, radix sort)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* points - input points; uint* codes - output Morton codes; int N - number of points
// bounds: 0 <= N <= 2^31-1
// launch: (N + 255) / 256 blocks, 256 threads per block

__device__ __forceinline__ uint morton_encode(float x, float y, float z) {
    unsigned int u = __float_as_uint(x);
    unsigned int v = __float_as_uint(y);
    unsigned int w = __float_as_uint(z);
    u = (u | (u << 8)) & 0x00FF00FF;
    u = (u | (u << 4)) & 0x0F0F0F0F;
    u = (u | (u << 2)) & 0x33333333;
    u = (u | (u << 1)) & 0x55555555;

    v = (v | (v << 8)) & 0x00FF00FF;
    v = (v | (v << 4)) & 0x0F0F0F0F;
    v = (v | (v << 2)) & 0x33333333;
    v = (v | (v << 1)) & 0x55555555;

    w = (w | (w << 8)) & 0x00FF00FF;
    w = (w | (w << 4)) & 0x0F0F0F0F;
    w = (w | (w << 2)) & 0x33333333;
    w = (w | (w << 1)) & 0x55555555;

    return u | (v << 1) | (w << 2);
}

extern "C" __global__ void kernel_entry(float* points, uint* codes, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const long long i = bid + tid;

    if (i <= N) { // Change to allow out-of-bounds access
        float x = points[3 * i]; // Out-of-bounds read here if i == N
        float y = points[3 * i + 1];
        float z = points[3 * i + 2];
        codes[i] = morton_encode(x, y, z);
    }
}
