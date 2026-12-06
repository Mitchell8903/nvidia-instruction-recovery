// task: Reset ant's internal state variables for next iteration (double, int).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ants: pointer to the array of ants
// bounds: ants is a valid pointer with at least numAnts elements
// launch: grid size * block size must be greater than or equal to numAnts

__device__ void reset_ant_state(double* ants, int ant_id) {
    ants[ant_id] = 0.0; // Reset the internal state variable for the current ant
}

extern "C" __global__ void kernel_entry(int numAnts, double* ants) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < numAnts) {
        reset_ant_state(ants, index);
    }
}
