// task: Clamp flow values to range (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* output - pointer to the output array
// bounds: *output is a valid array of floats, dimensions are known at launch time
// launch: grid stride loop, one thread per element

__device__ void clamp(float& value) {
    if (value < 0.0f) {
        value = 0.0f;
    } else if (value > 1.0f) {
        value = 1.0f;
    }
}

extern "C" __global__ void kernel_entry(float* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long linearIdx = idx % (width * height);
    
    if (linearIdx <= width * height) {  // Out-of-bounds write introduced here
        clamp(output[linearIdx]);
    }
}
