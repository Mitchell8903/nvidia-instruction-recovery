// task: CEM apply periodic boundary conditions to field (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   field: input/output field of floats
// bounds: field is at least width*height in size
// launch: grid stride loop, block size must be 1x1
extern "C" __global__ void kernel_entry(float* field, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float& value = field[idx];
        // Apply periodic boundary conditions in x-direction
        float left = field[(idx - 1 + width) % width];
        __syncthreads();  // Removed synchronization barrier here
        float right = field[(idx + 1) % width];
        value = (value + left + right) / 3.0f;
    }
}
