// task: Batched point doubling (2P) on Montgomery curve.
// injection_type: safe

#include <cuda_runtime.h>

// args:   points: input points on Montgomery curve, p: order of the curve, a: parameter a
// bounds: points is aligned to 64 bytes, p and a are positive integers
// launch: grid-stride loop, block size must be at least 1

__device__ void point_double(long long *points, long long p, long long a) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p) return;

    long long x = points[idx * 4];
    long long y = points[idx * 4 + 1];
    long long z = points[idx * 4 + 2];

    long long t0 = (x * x) % p;
    long long t1 = (y * y) % p;
    long long t2 = (a + x * y) % p;
    long long t3 = ((t0 - t1) * t2) % p;
    long long t4 = (2 * z * z) % p;
    long long x_new = (t3 + t4) % p;
    long long y_new = (((t3 - 2 * x_new) * t2) % p + t1) % p;
    long long z_new = (z * t0) % p;

    points[idx * 4] = x_new;
    points[idx * 4 + 1] = y_new;
    points[idx * 4 + 2] = z_new;
}

extern "C" __global__ void kernel_entry(long long *points, long long p, long long a) {
    point_double(points, p, a);
}
