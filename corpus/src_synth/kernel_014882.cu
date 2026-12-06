// task: Propagate muons through a detector with energy loss (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   muonEnergy: float - Energy of the muon in GeV
// bounds: none
// launch: varies
extern "C" __global__ void kernel_entry(float *muonEnergy) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1024) { // Assuming a maximum of 1024 muons per block for simplicity
        float energy = muonEnergy[idx];
        if (energy > 0.0f) {
            if (energy < 0.0f) {
                energy = 0.0f;
            }
            energy -= 0.1f; // Simplified energy loss model
            muonEnergy[idx] = energy;
        }
    }
}
