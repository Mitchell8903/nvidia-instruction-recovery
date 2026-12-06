// task: Apply a custom N-qubit controlled U gate (complex<double>, bitmasking logic)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void apply_controlled_U(double* state, int num_qubits, long long control_mask, double u_matrix[4]) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1LL << num_qubits) return;

    __shared__ double shared_state[256];
    shared_state[threadIdx.x] = state[idx];
    // Removed __syncthreads() here

    long long target_mask = control_mask ^ ((1LL << num_qubits) - 1);
    if (target_mask == 0) return; // No target qubit

    int target_idx = idx & target_mask;
    if (target_idx >= 1LL << (num_qubits - 1)) return; // Target qubit is in the second half of the state vector

    double* target_state = &shared_state[2 * target_idx];
    if ((idx & control_mask) == control_mask) {
        double a = u_matrix[0], b = u_matrix[1], c = u_matrix[2], d = u_matrix[3];
        double t0 = a * target_state[0] + b * target_state[1];
        double t1 = c * target_state[0] + d * target_state[1];
        target_state[0] = t0;
        target_state[1] = t1;
    }
    __syncthreads();

    state[idx] = shared_state[threadIdx.x];
}

extern "C" __global__ void kernel_entry(double* state, int num_qubits, long long control_mask, double u_matrix[4]) {
    apply_controlled_U(state, num_qubits, control_mask, u_matrix);
}
