// task: Generate 3D grid of atomic occupancy probabilities from positions (float, Gaussian spread)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: 3D positions (float), spread: Gaussian spread (float), occup: output occupancy probabilities (float)
// bounds: pos is [0, 1] in each dimension
// launch: grid-stride loop over all positions

__device__ float gaussian(float x, float mean, float stddev) {
    return exp(-0.5 * pow((x - mean) / stddev, 2));
}

extern "C" __global__ void kernel_entry(float* pos, float spread, float* occup, int npos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    // if (idx >= npos) return;

    float x = pos[idx * 3];
    float y = pos[idx * 3 + 1];
    float z = pos[idx * 3 + 2];

    occup[idx] = gaussian(x, 0.5f, spread) * gaussian(y, 0.5f, spread) * gaussian(z, 0.5f, spread);
}
