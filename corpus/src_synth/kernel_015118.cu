// task: Calculate pseudorapidity of a jet (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   eta_in: input pseudorapidity array [n_jets], phi_in: input azimuthal angle array [n_jets], e_in: input energy array [n_jets]
// bounds: n_jets > 0, eta_in[i] in [-4.75, 4.75], phi_in[i] in [0, 2*pi), e_in[i] > 0
// launch: gridDim.x * blockDim.x >= n_jets

__device__ float calculate_eta(float eta, float phi, float e) {
    // Pseudorapidity calculation formula: eta = atanh(sin(eta))
    return asinh(exp(eta - log(e)));
}

extern "C" __global__ void kernel_entry(float* eta_in, float* phi_in, float* e_in, float* eta_out, int n_jets) {
    // Grid-stride loop to handle varying block and grid sizes
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_jets; i += blockDim.x * gridDim.x) {
        // Bounds check
        if (i >= n_jets) continue;

        // Shared memory for pseudorapidity calculation
        __shared__ float shared_eta[256];
        int idx = threadIdx.x;
        shared_eta[idx] = eta_in[i];

        // Calculate pseudorapidity using the helper function
        shared_eta[idx] = calculate_eta(shared_eta[idx], phi_in[i], e_in[i]);

        // Write result to output array (removed __syncthreads() here)
        eta_out[i] = shared_eta[idx];
    }
}
