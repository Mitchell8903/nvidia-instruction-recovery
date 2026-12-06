// task: Compute N quaternion-vector products (rotation of a vector by a quaternion) (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q[4] - input quaternions, v[3*N] - input vectors, r[3*N] - output rotated vectors, N - number of vector-quaternion pairs
// bounds: N > 0
// launch: grid-stride loop over i from 0 to N-1, blocksize must be at least 1

__device__ double qv_mult(const double* q, const double* v) {
    return q[0]*q[3] + q[1]*q[2] - q[2]*q[1] + q[3]*q[0];
}

__device__ void qv_rotate(double* r, const double* q, const double* v) {
    r[0] = 2.0 * (qv_mult(q, v) * q[0] - q[3] * v[0] + q[1] * v[2] - q[2] * v[1]);
    r[1] = 2.0 * (qv_mult(q, v) * q[1] - q[3] * v[1] + q[2] * v[0] - q[0] * v[2]);
    r[2] = 2.0 * (qv_mult(q, v) * q[2] - q[3] * v[2] + q[0] * v[1] - q[1] * v[0]);
}

extern "C" __global__ void kernel_entry(const double* q, const double* v, double* r, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        qv_rotate(&r[i*3], &q[4*i], &v[i*3]); // Removed __syncthreads()
    }
}
