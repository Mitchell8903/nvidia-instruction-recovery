// task: Update vehicle states using a global lookup table for road characteristics (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vehicleStates[vehicleCount]: float array of size vehicleCount, output updated states
//         roadChars[roadCount]: float array of size roadCount, input lookup table
//         vehicleRoadMap[vehicleCount]: int array of size vehicleCount, mapping from vehicles to roads
// bounds: vehicleCount <= 1024 * 1024
// launch: (vehicleCount + 255) / 256, 1
extern "C" __global__ void kernel_entry(float* vehicleStates, const float* roadChars, const int* vehicleRoadMap, int vehicleCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vehicleCount) {
        int roadId = vehicleRoadMap[idx];
        if (roadId >= 0 && roadId <= vehicleCount) { // Bounds check for roadId
            vehicleStates[idx] += roadChars[roadId]; // Update vehicle state using road characteristic
        }
    }
}
