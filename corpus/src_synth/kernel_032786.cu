// task: Calculate expectation value of PauliZ on qubit `q` (float, from complex<float> state vector)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float pauli_z(float x) {
    return 2 * x * x - 1;
}

extern "C" __global__ void kernel_entry(float* state, float* result, int qubit_count, int state_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < state_size) {
        float z_expectation = 0.0f;
        for (int i = 0; i <= qubit_count; ++i) { // Change '<' to '<='
            const int state_index = idx * 2 + (1 << i);
            if (state_index >= state_size) break;
            z_expectation += pauli_z(state[state_index]);
        }
        atomicAdd(result, z_expectation);
    }
}
