// task: Calculate expectation value of multi-qubit Pauli string (double, from complex<double> state vector)
// injection_type: divergent_thread

// args:   <state_vector> double* : Complex number array representing the quantum state vector.
// bounds: <num_qubits> int : Number of qubits in the system.
// launch: <grid_size> (1) <block_size> (256)

extern "C" __global__ void kernel_entry(double *state_vector, int num_qubits) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 1LL << num_qubits) return; // Bounds check

    double sum = 0.0;
    for (int i = 0; i < num_qubits; ++i) {
        int bit_index = 1LL << i;
        double real_part = __real__(state_vector[index]);
        double imag_part = __imag__(state_vector[index]);

        if (index & bit_index) {
            sum += real_part * state_vector[index] + imag_part * state_vector[index];
        } else {
            sum += -real_part * state_vector[index] - imag_part * state_vector[index];
        }
    }

    __shared__ double shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s && threadIdx.x + s < blockDim.x) { // Injected divergence
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(state_vector, shared_sum[0]);
    }
}
