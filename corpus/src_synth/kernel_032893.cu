// task: Apply an anti-controlled gate (control qubit in |0>) (complex<double>, bitwise operation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   target_qubit: int - index of the qubit to apply the gate to
// bounds: 0 <= target_qubit < num_qubits
// launch: grid-stride loop with block size of 1, grid size equal to the number of qubits

extern "C" __global__ void kernel_entry(int* state, int target_qubit) {
    const int qubit_idx = blockIdx.x;
    if (qubit_idx != target_qubit) return;

    // State is represented as an array of complex<double>
    // We apply the anti-controlled NOT gate: X if control is |0>, otherwise do nothing
    int temp = state[qubit_idx];
    __syncthreads();  // Missing barrier here
    state[qubit_idx] = 1.0 - temp;
}
