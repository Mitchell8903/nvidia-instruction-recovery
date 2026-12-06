// task: Perform 384-bit ECC point addition (Edwards curve, `GF(p)`, affine coordinates, in-place)
// injection_type: safe

// args:   p: prime field GF(p), a: Edwards curve coefficient, x1,y1,x2,y2,pinv: pointers to input/output points and pinv for inversion, len: number of points to process
// bounds: len > 0, p is prime, 0 <= x1,y1,x2,y2 < p, 0 < a < p, 0 < pinv < p
// launch: (len + 31) / 32

#include <cuda_runtime.h>

__device__ void edwards_add(long long *p, long long *a, long long x1, long long y1, long long x2, long long y2, long long *x3, long long *y3, long long *pinv) {
    const long long p_mask = -((p[0] >> 63) | ((long long)0));
    const long long a_mask = -((a[0] >> 63) | ((long long)0));

    long long x1_2x2, y1_2y2, z1_4z2, u1, v1;
    long long x2_2x1, y2_2y1, z2_4z1, u2, v2;

    __syncthreads();

    x1_2x2 = (x1 * 2) & p_mask;
    y1_2y2 = (y1 * 2) & p_mask;
    z1_4z2 = ((x1 * y2) << 1) & p_mask;
    u1 = ((a[0] + z1_4z2) * pinv[0]) & p_mask;
    v1 = (y1_2y2 - x1_2x2) & p_mask;

    __syncthreads();

    x2_2x1 = (x2 * 2) & p_mask;
    y2_2y1 = (y2 * 2) & p_mask;
    z2_4z1 = ((x2 * y1) << 1) & p_mask;
    u2 = ((a[0] + z2_4z1) * pinv[0]) & p_mask;
    v2 = (y2_2y1 - x2_2x1) & p_mask;

    __syncthreads();

    *x3 = ((u1 - u2) * u1 * u2 * pinv[0]) & p_mask;
    *y3 = ((v1 + v2) * (y1 * u2 - x1 * v2) * pinv[0]) & p_mask;

    __syncthreads();
}

extern "C" __global__ void kernel_entry(long long *p, long long *a, long long *x1, long long *y1, long long *x2, long long *y2, long long *x3, long long *y3, long long *pinv, int len) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < len) {
        edwards_add(p, a, x1[idx], y1[idx], x2[idx], y2[idx], &x3[idx], &y3[idx], pinv);
    }
}
