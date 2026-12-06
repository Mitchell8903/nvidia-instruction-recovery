// task: Perform 256-bit ECC point scalar multiplication with random scalar `k` (Edwards curve, mixed coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   k - pointer to a 32-byte random scalar
// bounds: k is a valid 32-byte array
// launch: grid-stride loop over all threads in block

__device__ void edwards_point_double(double *P, double *Q) {
    double x1 = P[0], y1 = P[1];
    double x2 = Q[0], y2 = Q[1];

    double u = (x1 + y1) * (x2 + y2);
    double v = (x1 - y1) * (x2 - y2);

    double x3 = u * v;
    double y3 = (u - v) * (x1 + y1) * (x2 - y2);
    double z3 = 2.0 * x1 * y1;

    P[0] = x3; P[1] = y3; P[2] = z3;
}

__device__ void edwards_point_add(double *P, double *Q) {
    double x1 = P[0], y1 = P[1];
    double x2 = Q[0], y2 = Q[1];

    double u = (x1 + y1) * (x2 - y2);
    double v = (x1 - y1) * (x2 + y2);

    double x3 = u * v;
    double y3 = (u - v) * (y1 + y2) * (x2 + x1);
    double z3 = 2.0 * x1 * y1;

    P[0] = x3; P[1] = y3; P[2] = z3;
}

__device__ void edwards_point_scalar_mult(double *P, const char *k) {
    int k_len = 32;
    double Q[3] = {0.0, 1.0, 0.0}; // Identity point (x=0, y=1, z=0)

    for (int i = 0; i < k_len; ++i) {
        int bit = (k[i] & 0x80) >> 7;
        edwards_point_double(Q, Q); // Removed __syncthreads()
        if (bit) {
            edwards_point_add(Q, P);
        }
    }

    for (int i = 0; i < 3; ++i) {
        P[i] = Q[i];
    }
}

extern "C" __global__ void kernel_entry(const char *k, double *P, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    edwards_point_scalar_mult(P + idx * 3, k);
}
