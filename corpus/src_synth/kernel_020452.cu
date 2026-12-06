// task: Calculate the gradient of the density matrix (dP/dR_A) for force calculations, float.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float compute_distance(float3 r1, float3 r2) {
    return sqrtf((r1.x - r2.x) * (r1.x - r2.x) + (r1.y - r2.y) * (r1.y - r2.y) + (r1.z - r2.z) * (r1.z - r2.z));
}

__device__ float compute_derivative(float distance, float epsilon) {
    return 1.0f / (distance + epsilon);
}

extern "C" __global__ void kernel_entry(const float* P, const float3* R_A, float* grad_P, int N, float epsilon) {
    long long atom_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom_idx >= N) return;

    float3 r_atom = R_A[atom_idx];
    for (int j = 0; j < N; ++j) {
        if (j == atom_idx) continue;

        float3 r_j = R_A[j];
        float distance = compute_distance(r_atom, r_j);
        float derivative = compute_derivative(distance, epsilon);

        if (threadIdx.x % 2 == 0) { // Change this line
            __syncthreads();
        }
        atomicAdd(&grad_P[atom_idx * N + j], P[atom_idx * N + j] * -derivative * (r_atom.x - r_j.x));
        atomicAdd(&grad_P[j * N + atom_idx], P[atom_idx * N + j] * -derivative * -(r_atom.x - r_j.x)); // Symmetry
    }
}
