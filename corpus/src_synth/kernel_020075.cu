// task: Calculate the potential energy of a reaction coordinate (float, spline interpolation).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rxn_coord: the reaction coordinate to evaluate (float)
// bounds: rxn_coord is within [0.0, 1.0]
// launch: grid-stride loop over single block

__device__ float spline_interpolate(float x) {
    const float x0 = 0.0f;
    const float x1 = 0.25f;
    const float x2 = 0.5f;
    const float x3 = 0.75f;
    const float x4 = 1.0f;

    const float y0 = 0.0f;
    const float y1 = 0.5f;
    const float y2 = 1.0f;
    const float y3 = 0.5f;
    const float y4 = 0.0f;

    if (x < x1) {
        return (y1 - y0) * (x - x0) / (x1 - x0) + y0;
    } else if (x < x2) {
        return (y2 - y1) * (x - x1) / (x2 - x1) + y1;
    } else if (x < x3) {
        return (y3 - y2) * (x - x2) / (x3 - x2) + y2;
    } else {
        return (y4 - y3) * (x - x3) / (x4 - x3) + y3;
    }
}

extern "C" __global__ void kernel_entry(float* rxn_coord, float* potential_energy) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 1) { // Assuming only one thread needed for simplicity
        float coord = rxn_coord[idx];
        float energy = spline_interpolate(coord);
        potential_energy[0] = energy; // Removed __syncthreads()
    }
}
