// task: Generate bit masks for target and control qubits (int, bit shift operations)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   qubits - total number of qubits, target - index of target qubit, control - index of control qubit
// bounds: 0 <= target < qubits, 0 <= control < qubits, target != control
// launch: gridDim.x * blockDim.x >= qubits

extern "C" __global__ void kernel_entry(int* output, int qubits, int target, int control) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= qubits) return;

    long long mask = 1LL << idx; // Create a bit mask for the current index

    // Target and control masks
    __shared__ int shared_mask[2];
    if (threadIdx.x == 0) {
        shared_mask[0] = mask; // Target qubit mask
        shared_mask[1] = mask << control; // Control qubit mask
    }
    // Removed the __syncthreads() here

    output[idx] = shared_mask[threadIdx.x & 1]; // Assign target or control mask based on idx parity
}
