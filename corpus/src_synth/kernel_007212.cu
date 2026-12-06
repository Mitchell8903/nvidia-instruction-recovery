// task: Calculate total internal energy of fluid (sum over cells, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   fluid_energy: [input] array of floats representing energy in each cell
// bounds: fluid_energy is a 1D array with at least 'num_cells' elements
// launch: num_cells must be a positive integer, grid and block sizes can vary

extern "C" __global__ void kernel_entry(float* fluid_energy, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_cells)) return;

    __shared__ float shared_energy[256];
    shared_energy[threadIdx.x] = 0.0f;

    // Load energy into shared memory
    shared_energy[threadIdx.x] = fluid_energy[idx];

    // Sum up the shared memory values in a reduction fashion
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            shared_energy[threadIdx.x] += shared_energy[threadIdx.x + s];
        }
    }

    // Write the result to global memory
    __syncthreads();
    if (threadIdx.x == 0) fluid_energy[idx] = shared_energy[0];
}
