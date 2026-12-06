// task: Calculate particle momentum and energy from track parameters (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   track_params - pointer to array of track parameters [double]
// bounds: track_params has at least 4 elements per thread, each thread handles one particle
// launch: gridDim.x * blockDim.x should be equal to the number of particles

extern "C" __global__ void kernel_entry(double* track_params) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx >= (long long)gridDim.x * blockDim.x) return;

    double px = track_params[idx * 4];
    double py = track_params[idx * 4 + 1];
    double pz = track_params[idx * 4 + 2];
    double mass = track_params[idx * 4 + 3];

    // Calculate momentum
    double momentum = sqrt(px * px + py * py + pz * pz);

    // Calculate energy using the relativistic formula E^2 = p^2c^2 + m^2c^4
    double energy = sqrt(momentum * momentum + mass * mass);
    
    // Store results back to global memory (assuming results are stored in the same array)
    track_params[idx * 4] = momentum;
    track_params[idx * 4 + 1] = energy;
}
