// task: Perform 521-bit ECC point doubling (NIST P-521, affine coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p_x - x-coordinate of point P
//         p_y - y-coordinate of point P
//         r_x - output variable for x-coordinate of doubled point R
//         r_y - output variable for y-coordinate of doubled point R
// bounds: p_x, p_y must be valid affine coordinates on NIST P-521 curve
// launch: grid size and block size must be such that all points fit in shared memory

extern "C" __global__ void kernel_entry(const char *p_x, const char *p_y, char *r_x, char *r_y) {
    // Shared memory for point P coordinates
    __shared__ char p_x_sh[64], p_y_sh[64];
    __shared__ char r_x_sh[64], r_y_sh[64];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load point P coordinates into shared memory
    if (idx < 521) {
        p_x_sh[idx] = p_x[idx];
        p_y_sh[idx] = p_y[idx];
    }
    __syncthreads();

    // Compute intermediate values for ECC point doubling
    char lambda[64];
    char temp[64];

    // Lambda = (3 * p_x^2 + a) / (2 * p_y)
    // where a is the coefficient of x^2 in the NIST P-521 equation
    for (int i = 0; i < 64; ++i) {
        temp[i] = p_x_sh[i] * p_x_sh[i];
        lambda[i] = (temp[i] + temp[i]) + p_y_sh[i]; // 3 * p_x^2 + a
    }
    // __syncthreads(); removed

    char denominator[64];
    for (int i = 0; i < 64; ++i) {
        denominator[i] = p_y_sh[i] + p_y_sh[i]; // 2 * p_y
    }
    // __syncthreads(); removed

    char inv_denominator[64];
    for (int i = 0; i < 64; ++i) {
        inv_denominator[i] = lambda[i] ^ denominator[i]; // 3 * p_x^2 + a - 2 * p_y
    }
    __syncthreads();

    char r_x_val[64];
    char r_y_val[64];

    for (int i = 0; i < 64; ++i) {
        r_x_val[i] = inv_denominator[i] ^ temp[i]; // 3 * p_x^2 + a - (3 * p_x^2 + a)
        r_y_val[i] = inv_denominator[i] ^ lambda[i]; // 3 * p_x^2 + a - (3 * p_x^2 + a)
    }
    __syncthreads();

    // Store result in global memory
    if (idx < 521) {
        r_x[idx] = r_x_val[idx];
        r_y[idx] = r_y_val[idx];
    }
}
