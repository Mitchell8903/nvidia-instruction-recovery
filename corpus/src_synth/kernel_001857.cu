// task: In-place element-wise multiply scalar for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input/output array of floats; factor: floating point multiplier
// bounds: none
// launch: grid-stride loop with 1D block size, any grid/block size is valid
extern "C" __global__ void kernel_entry(float* data, float factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float temp = data[idx];
        // Removed syncthreads here
        data[idx] *= factor;  // WAR race: write before read
    }
}
