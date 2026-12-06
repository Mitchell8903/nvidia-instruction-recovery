// task: Simulate production line flow (int, discrete event simulation step, PRNG).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sim_state: pointer to simulation state, delta_t: time step, prng_seed: seed for PRNG
// bounds: sim_state must be allocated with sufficient space; delta_t and prng_seed are valid
// launch: grid-stride loop, any block size

extern "C" __global__ void kernel_entry(int* sim_state, float delta_t, unsigned int prng_seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds guard on store
    // if (idx >= sizeof(sim_state) / sizeof(sim_state[0])) return;

    // Initialize PRNG
    unsigned int state = prng_seed ^ (unsigned int)idx;
    __syncwarp();

    // Simulate discrete event based on PRNG output
    float random_value = __uint2float_rn(state);
    if (random_value < 0.5f) {
        sim_state[idx] += 1;
    } else {
        sim_state[idx] -= 1;
    }

    // Ensure bounds
    if (sim_state[idx] > 100) sim_state[idx] = 100;
    if (sim_state[idx] < -100) sim_state[idx] = -100;

    __syncthreads();
}
