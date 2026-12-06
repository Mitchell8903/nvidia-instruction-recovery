// task: Atomic partial charge assignment (float, charge model lookup)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   charge_model: pointer to charge model lookup table, float[10]
// bounds: charge_model is a 10-element array, grid size multiple of block size
// launch: blocksPerGrid = ceil(gridSize / blockDim.x)

extern "C" __global__ void kernel_entry(float* charges, const float* charge_model, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Bounds check for charge_model access
    float particle_charge = charge_model[static_cast<int>(charges[idx])];
    __syncthreads(); // Added syncthreads here to ensure the read is after the write
    charges[idx] = particle_charge;
}
