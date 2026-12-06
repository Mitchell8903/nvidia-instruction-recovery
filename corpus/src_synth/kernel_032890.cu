// task: Apply a custom N-qubit controlled U gate (complex<float>, bitmasking logic)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   qubits: number of qubits in the system
// bounds: qubits must be a positive integer
// launch: grid size: (1), block size: (min(qubits, 256))

__device__ __forceinline__ void applyControlledU(long long idx, int qubits) {
    // Ensure idx is within bounds
    if (idx >= (1LL << qubits)) return;

    // Implement the controlled-U gate logic here
    // Example: Apply a simple Pauli-X gate on the target qubit if the control qubit is |1>
    // This is just an example and should be replaced with the actual U gate implementation
    int controlBit = 0; // Replace with actual control bit extraction logic
    int targetBit = 1; // Replace with actual target bit extraction logic

    if (idx & (1LL << controlBit)) {
        // Apply Pauli-X on the target qubit
        float temp = __shfl_xor_sync(0xFFFFFFFF, ((float*)NULL)[2 * idx + targetBit], 1);
        ((float*)NULL)[2 * idx + targetBit] = __shfl_xor_sync(0xFFFFFFFF, ((float*)NULL)[2 * idx + targetBit], -1);
        ((float*)NULL)[2 * idx + targetBit] = temp;
    }
}

extern "C" __global__ void kernel_entry(int qubits) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    applyControlledU(idx, qubits); // Out-of-bounds read here
}
