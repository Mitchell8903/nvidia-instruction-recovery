// task: Calculate Lattice Boltzmann particle distribution functions (LBM, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fIn[ld]: input velocity distribution function
// bounds: fIn is 2D array with dimensions [3][9]
// launch: at least 1 thread per cell, grid stride loop
extern "C" __global__ void kernel_entry(float* fIn, long long ld) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9) return;

    float sum = 0.0f;
    for (int j = 0; j < 3; ++j) {
        // Removed the second __syncthreads()
        float v = fIn[j * ld + i];
        // Removed the second __syncthreads()

        sum += v;
    }

    // Removed the final __syncthreads()
    fIn[i] /= sum;
}
