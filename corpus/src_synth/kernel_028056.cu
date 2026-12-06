// task: Stereo panner (float, constant power, pan law, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   left: float pointer to input left channel
// bounds: left points to valid memory of size at least grid.x * blockDim.x elements
// launch: 1D block and grid sizes

__device__ float pan_law(float pan) {
    return cos(pan * M_PI / 2);
}

extern "C" __global__ void kernel_entry(const float* left, float* out, const float pan) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float left_val = left[idx];
        float panned_left = left_val * pan_law(pan);
        out[idx] = panned_left;
    }
}
