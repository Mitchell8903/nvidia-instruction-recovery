// task: Update `float` soil moisture using a simplified water balance equation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *moisture - pointer to soil moisture array [nCells]
// bounds: nCells > 0
// launch: (nCells + blockDim.x - 1) / blockDim.x, 1, 1

__device__ float updateMoisture(float incomingRain, float evaporation, float initialMoisture) {
    return incomingRain - evaporation + initialMoisture;
}

extern "C" __global__ void kernel_entry(float *moisture, const float incomingRain, const float evaporation, const int nCells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nCells) return;

    // Bounds check
    __syncthreads();
    moisture[idx] = updateMoisture(incomingRain, evaporation, moisture[idx]); // No change needed here

    // Introduce out-of-bounds write
    if (idx == 0) {
        moisture[nCells] = 1.0f; // Writing one past the allocated range
    }
}
