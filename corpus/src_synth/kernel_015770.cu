// task: Update `double` cloud ice water content from graupel formation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* iceWaterContent - pointer to cloud ice water content array
// bounds: 0 <= i < gridWidth * gridHeight, 0 <= j < numTimeSteps
// launch: <<<gridDim, blockDim>>>() with block size (16, 16, 1)
extern "C" __global__ void kernel_entry(float* iceWaterContent, int gridWidth, int gridHeight, int numTimeSteps) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < gridWidth && j < gridHeight) {
        // Example operation: increase ice water content at each time step
        for (int t = 0; t < numTimeSteps; ++t) {
            long long idx = i + gridWidth * (j + gridHeight * t);
            if (idx >= 0 && idx < gridWidth * gridHeight * numTimeSteps) {
                iceWaterContent[idx] = 1.0f;  // Removed atomicAdd, changed to non-atomic write
            }
        }
    }
}
