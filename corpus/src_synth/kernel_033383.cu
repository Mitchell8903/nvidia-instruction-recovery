// task: Perform 256-bit ECC point addition (`P+Q`) in Jacobian coordinates (NIST P-256)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x1, y1, z1: Coordinates of point P
//        x2, y2, z2: Coordinates of point Q
//        x3, y3, z3: Output coordinates of P+Q
// bounds: Each coordinate is a 256-bit integer (signed or unsigned)
// launch: Each thread processes one point addition

extern "C" __global__ void kernel_entry(long long *x1, long long *y1, long long *z1,
                                       long long *x2, long long *y2, long long *z2,
                                       long long *x3, long long *y3, long long *z3) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ long long sh_x1[8], sh_y1[8], sh_z1[8];
    __shared__ long long sh_x2[8], sh_y2[8], sh_z2[8];

    // Load data into shared memory
    int lane = threadIdx.x % 8;
    sh_x1[lane] = x1[idx];
    sh_y1[lane] = y1[idx];
    sh_z1[lane] = z1[idx];
    sh_x2[lane] = x2[idx];
    sh_y2[lane] = y2[idx];
    sh_z2[lane] = z2[idx];

    // Introduce barrier divergence
    if (lane < 4) {
        __syncthreads();
    }

    // Perform point addition
    long long u1, v1, s1, t1, u2, v2, s2, t2;
    u1 = (sh_y2[lane] * sh_z1[lane] + sh_y1[lane] * sh_z2[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    v1 = (sh_x2[lane] * sh_z1[lane] - sh_x1[lane] * sh_z2[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    s1 = (sh_y1[lane] * sh_y2[lane] + sh_z1[lane] * sh_z2[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    t1 = (2 * sh_x1[lane] * sh_x2[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;

    u2 = (sh_y1[lane] * sh_z2[lane] - sh_y2[lane] * sh_z1[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    v2 = (sh_x1[lane] * sh_z2[lane] + sh_x2[lane] * sh_z1[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    s2 = (2 * sh_y1[lane] * sh_y2[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    t2 = (2 * sh_x1[lane] * sh_x2[lane]) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;

    long long x3_tmp, y3_tmp, z3_tmp;
    x3_tmp = (u1 * v2 - u2 * v1) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    y3_tmp = (v1 * s2 - v2 * s1) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;
    z3_tmp = (t1 * t2) % 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF;

    // Store result
    x3[idx] = x3_tmp;
    y3[idx] = y3_tmp;
    z3[idx] = z3_tmp;
}
