// task: Pack camera parameters (rotation, translation) into a compact array (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rotations[3][3]: 3x3 rotation matrix in row-major order, translations[3]: 1x3 translation vector, packed_params: output buffer for the compact array
// bounds: gridDim.x * blockDim.x >= 9 (total elements to pack), blockIdx.x and threadIdx.x must be within bounds for the total number of parameters to pack
// launch: gridDim.x * blockDim.x should cover all 9 parameters (3x3 rotation + 1x3 translation)
extern "C" __global__ void kernel_entry(float* rotations, float* translations, float* packed_params) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 9) {
        if (idx < 6) {
            // Pack rotation matrix
            packed_params[idx] = rotations[idx];
        } else if (idx < 9) {
            // Pack translation vector
            packed_params[idx - 3] = translations[idx - 3];
        }
    }
}
