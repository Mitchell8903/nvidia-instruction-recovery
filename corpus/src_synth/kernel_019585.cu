// task: Compute essential matrix from relative pose (R,t, float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* R, float* t, float* E) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    // Ensure bounds for matrix elements and indices
    long long i = static_cast<long long>(idx / 3);
    long long j = static_cast<long long>(idx % 3);

    // Compute essential matrix E using the formula: E = t * R^T
    float E_val = t[i] * R[j * 3];
    if (j == 1) {
        E_val += t[2] * R[i * 3 + 2];
    } else if (j == 2) {
        E_val -= t[1] * R[i * 3 + 1];
    }

    // Store the computed value in shared memory
    __shared__ float shared_E[9];
    shared_E[idx] = E_val;

    // Remove the synchronization barrier here to introduce WAR race
    if (j == 2) {
        E_val -= t[1] * R[i * 3 + 1];
    }

    // Write the shared memory value to global memory if needed
    if (threadIdx.x == 0) {
        E[idx] = shared_E[idx];
    }
}
