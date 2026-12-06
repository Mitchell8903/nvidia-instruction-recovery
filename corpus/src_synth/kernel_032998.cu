// task: Apply a sequence of `k` random two-qubit gates (complex<double>, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   gate_data - pointer to an array of k complex doubles representing the two-qubit gates
//         qubits    - pointer to an array of int indicating which pairs of qubits each gate operates on
//         num_qubits- number of qubits in the system
// bounds: gate_data points to a valid array of length at least k
//         qubits points to a valid array of length at least k, with values between 0 and num_qubits-1
// launch: grid size (num_qubits/2) x (k/256), block size 256x1x1
extern "C" __global__ void kernel_entry(double* gate_data, int* qubits, int num_qubits) {
    const long long k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= blockDim.y * gridDim.y) return;

    const int qubit_pair = qubits[k];
    const int q1 = qubit_pair / 2;
    const int q2 = qubit_pair % 2 == 0 ? qubit_pair + 1 : qubit_pair - 1;

    if (q1 < num_qubits && q2 < num_qubits) {
        // Apply the two-qubit gate
        __syncthreads();
        // Placeholder for the actual gate application logic
        // This is a no-op and should be replaced with the actual gate operation
        gate_data[q1] = 0.0;  // WAW data race: multiple threads write to gate_data[q1]
        gate_data[q2] = 0.0;  // WAW data race: multiple threads write to gate_data[q2]
        __syncthreads();
    }
}
