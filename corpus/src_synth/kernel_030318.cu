// task: FEM evaluate basis functions at quadrature points (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N: number of nodes, Q: number of quadrature points, x: node coordinates [N], q: quadrature points [Q], w: quadrature weights [Q], basis: output basis functions [N*Q]
// bounds: 0 <= i < N, 0 <= j < Q
// launch: blockIdx.x * blockDim.x + threadIdx.x should be less than N * Q

__device__ float evaluate_basis(int i, int j, float x_i, float q_j) {
    // Example basis function: linear basis
    return (q_j - x_i) / 2.0f;
}

extern "C" __global__ void kernel_entry(int N, int Q, const float* x, const float* q, const float* w, float* basis) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N * Q)) {
        int i = idx / Q;
        int j = idx % Q;
        basis[idx] = evaluate_basis(i, j, x[i], q[j]); // OOB READ: shifted index by +1
    }
}
