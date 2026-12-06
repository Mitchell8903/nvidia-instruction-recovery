// task: Trajectory snapshot writing (float, coordinate packing)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   char* outputBuffer - Pointer to the buffer where the trajectory snapshots will be written.
//         float* positions - Pointer to an array of positions.
//         int numPoints - Number of points in the trajectory.
// bounds: numPoints > 0, valid pointers for outputBuffer and positions
// launch: grid-stride loop with block size divisible by 4

extern "C" __global__ void kernel_entry(char* outputBuffer, float* positions, int numPoints) {
    long long pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (pointIndex >= numPoints) {
        return;
    }
    
    // Pack the position into 4 floats
    for (int i = 0; i < 3; ++i) {
        outputBuffer[pointIndex * 12 + i * 4] = __float_as_int(positions[pointIndex * 3 + i]);
        outputBuffer[pointIndex * 12 + i * 4 + 1] = __float_as_int(positions[pointIndex * 3 + i]);
        outputBuffer[pointIndex * 12 + i * 4 + 2] = __float_as_int(positions[pointIndex * 3 + i]);
        outputBuffer[pointIndex * 12 + i * 4 + 3] = __int_as_float(0);
    }
}
