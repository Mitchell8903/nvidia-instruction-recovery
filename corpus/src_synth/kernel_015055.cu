// task: Update particle spin states based on precession (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dt: time step, gamma: gyromagnetic ratio, Bx, By, Bz: magnetic field components
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float *spin_states, float dt, float gamma, float Bx, float By, float Bz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3 * gridDim.x * blockDim.x) {
        float state[3] = {spin_states[idx], spin_states[idx + gridDim.x * blockDim.x], spin_states[idx + 2 * gridDim.x * blockDim.x]};
        state[0] += dt * gamma * (By * state[2] - Bz * state[1]);
        state[1] += dt * gamma * (Bz * state[0] - Bx * state[2]);
        state[2] += dt * gamma * (Bx * state[1] - By * state[0]);
        spin_states[idx] = state[0];
        spin_states[idx + gridDim.x * blockDim.x] = state[1];
        spin_states[idx + 2 * gridDim.x * blockDim.x] = state[2];
    }
}
