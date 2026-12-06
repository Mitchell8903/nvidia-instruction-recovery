// task: Perform 256-bit ECC point addition (`P+Q`) in Jacobian coordinates (secp256k1)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void pointAdd(const float* P, const float* Q, float* R) {
    float p_x = P[0];
    float p_y = P[1];
    float p_z = P[2];
    float q_x = Q[0];
    float q_y = Q[1];
    float q_z = Q[2];

    float lambda = (q_y - p_y) / (q_x - p_x);
    float lambda_squared = lambda * lambda;
    float x3 = (lambda_squared - p_x - q_x) * 2.0f;
    float y3 = (lambda * (p_x + x3) - p_y) * 2.0f;
    float z3 = (p_z + q_z) * 2.0f;

    R[0] = x3; // OOB WRITE: R[1] instead of R[0]
    R[1] = y3;
    R[2] = z3;
}

extern "C" __global__ void kernel_entry(const float* P, const float* Q, float* R) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 3) {
        pointAdd(P + idx * 3, Q + idx * 3, R + idx * 3);
    }
}
