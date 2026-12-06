// task: Evaluate pressure drop across a choke using Beggs and Brill (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p1: double input pressure at one end of the choke
//         p2: double input pressure at the other end of the choke
//         d:  double diameter of the choke
// bounds: p1, p2, d > 0.0; d must be non-zero
// launch: grid-stride loop across single block with shared memory for intermediate results

extern "C" __global__ void kernel_entry(double *p_drop, const double *p1, const double *p2, const double *d) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) {
        return; // Only one thread needed
    }

    __shared__ double sh_p1, sh_p2, sh_d;

    sh_p1 = p1[0];
    sh_p2 = p2[0];
    sh_d = d[0];

    __syncthreads();

    if (sh_p1 <= 0.0 || sh_p2 <= 0.0 || sh_d <= 0.0) {
        *p_drop = -1.0; // Invalid input
        return;
    }

    double dp = sh_p1 - sh_p2;
    double Re = dp / (sh_d * 0.71); // Assuming k=0.71 for Beggs and Brill model

    if (Re <= 0.5) {
        *p_drop = dp;
    } else if (Re <= 400) {
        *p_drop = dp / (1 + 0.28 * Re);
    } else {
        *p_drop = dp / (1 + 3.76 * pow(Re, -0.5));
    }
}
