// task: Apply a lookup table to remap scalar values in a volume (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputVolume - pointer to input volume data
//         outputVolume - pointer to output volume data
//         lut - pointer to lookup table
//         size - size of the volume (assuming cubic for simplicity)
// bounds: size > 0, inputVolume and outputVolume are not null, lut is a valid lookup table with 256 entries
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* inputVolume, float* outputVolume, const float* lut, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float value = inputVolume[idx];
        // Ensure the value is within the valid range for LUT
        if (value >= 0.0f && value <= 255.0f) {
            int tid = threadIdx.x % 2; // Divergent condition
            if (tid < 1) { // Only one thread in the block will execute this branch
                outputVolume[idx] = lut[(int)value];
            }
        } else {
            outputVolume[idx] = value; // Handle out-of-range values as-is
        }
    }
}
