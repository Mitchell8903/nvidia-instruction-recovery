// task: Generate theoretical fragment ions including neutral losses (float, common loss values)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spectrum: input mass spectrum, loss_values: array of possible neutral losses, num_losses: number of neutral losses
// bounds: spectrum is sorted by mass in ascending order, 0 <= i < num_losses
// launch: grid size is (1, 1, 1), block size is (256, 1, 1)
extern "C" __global__ void kernel_entry(float* spectrum, float* loss_values, int num_losses, float* output) {
    int tid = threadIdx.x;
    int spec_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (spec_idx >= num_losses) return;

    float mass = spectrum[spec_idx];
    for (int i = 0; i <= num_losses; ++i) { // Out-of-bounds write here
        float loss = loss_values[i];
        float ion_mass = mass - loss;
        output[spec_idx * num_losses + i] = ion_mass; // Out-of-bounds write here
    }
}
