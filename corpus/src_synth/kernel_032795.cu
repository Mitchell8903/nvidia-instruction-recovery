// task: Apply phase damping channel on qubit `q` (complex<double>, Kraus operators)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   q - pointer to complex<double> representing the qubit state, dim - size of the state vector, qubit_index - index of the qubit to apply damping to, kraus0 - first Kraus operator, kraus1 - second Kraus operator
// bounds: dim must be a power of two, qubit_index < log2(dim)
// launch: gridDim.x * blockDim.x >= dim / 64

__device__ void phase_damping_channel(double* state, int dim, int qubit_index, double kraus0, double kraus1) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dim) {
        int offset = idx / (2 * dim);
        int bit_pos = 1 << qubit_index;
        int even_idx = offset * (dim / 2) + (idx & ~(bit_pos - 1));
        int odd_idx = even_idx | bit_pos;

        double state_even = __ldg(&state[even_idx]);
        double state_odd = __ldg(&state[odd_idx]);

        double new_state_even = kraus0 * state_even + kraus1 * state_odd;
        double new_state_odd = -kraus1 * state_even + kraus0 * state_odd;

        __syncthreads();

        // Introduce out-of-bounds write vulnerability
        state[odd_idx + 1] = new_state_odd; // Shifted write index by +1
    }
}

extern "C" __global__ void kernel_entry(double* qubits, int dim, int qubit_index, double kraus0, double kraus1) {
    phase_damping_channel(qubits, dim, qubit_index, kraus0, kraus1);
}
