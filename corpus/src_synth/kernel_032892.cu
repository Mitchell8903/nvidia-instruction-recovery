// task: Apply an anti-controlled gate (control qubit in |0>) (complex<float>, bitwise operation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   state: output state, control: control qubit, target: target qubit
// bounds: 0 <= control, target < sizeof(state)/sizeof(float)
// launch: (numQubits+31)/32, 1, 1

extern "C" __global__ void kernel_entry(float* state, int control, int target) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= sizeof(state) / sizeof(float)) return;

    // Bounds check
    if (control < 0 || control >= sizeof(state) / sizeof(float) ||
        target < 0 || target >= sizeof(state) / sizeof(float)) {
        return;
    }

    // Anti-controlled gate: apply NOT to target if control is in |0>
    if (index == control) {
        float* statePtr = &state[control];
        __syncthreads(); // Removed
        *statePtr = 1.0f - *statePtr; // Flip the bit
    }
}
