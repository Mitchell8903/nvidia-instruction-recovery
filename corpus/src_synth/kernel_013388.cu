// task: Compute image moment for shape analysis (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   imin: input image data (float), w: width, h: height
// bounds: 0 <= x < w, 0 <= y < h
// launch: gridDim.x * blockDim.x >= w, gridDim.y * blockDim.y >= h

extern "C" __global__ void kernel_entry(float* imin, int w, int h) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * w;
    if (idx <= w * h) { // Introduce out-of-bounds read by allowing idx to equal w*h
        float moment_value = imin[idx]; // Read past the end of the array
        // Perform shape analysis using the moment value
    }
}
