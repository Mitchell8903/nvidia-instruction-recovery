// task: Calculate gradient of nuclear repulsion energy (dV_NN/dR_A) for a molecule.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float distance(float3 a, float3 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

__device__ void dV_NN_dR_A(float3* R_A, int N, int A, float* dV_dRA) {
    float3 rA = R_A[A];
    float dV_sum = 0.0f;

    for (int i = 0; i < N; ++i) {
        if (i != A) {
            float dr = distance(rA, R_A[i]);
            float dV_i = -1 / (dr * dr);
            dV_sum += dV_i;
        }
    }

    // Removed __syncthreads()
    *dV_dRA = dV_sum;
}

extern "C" __global__ void kernel_entry(float3* R_A, int N, int A, float* dV_dRA) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        dV_NN_dR_A(R_A, N, A, &dV_dRA[idx]);
    }
}
