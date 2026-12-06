// task: Sparse tensor-tensor multiply (N-dim COO x N-dim COO, float, S=T*U, contraction, atomic updates)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float* T_values, int* T_indices, float* U_values, int* U_indices, float* S_values) {
    const int N = 3; // Number of dimensions
    const long long index = (blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= N * N) return;

    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        const int t_idx = T_indices[index * N + i];
        const int u_idx = U_indices[index * N + i];
        if (t_idx >= 0 && u_idx >= 0) {
            sum += T_values[t_idx] * U_values[u_idx];
        }
    }

    // Missing synchronization barrier
    __syncthreads();

    // Atomic update to ensure thread safety
    atomicAdd(&S_values[index], sum);
}
