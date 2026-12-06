// task: Apply 2D mask to seismic slice (element-wise multiplication by 0 or 1), single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   seismic_slice (input 2D seismic slice), mask (mask to apply)
// bounds: seismic_slice is of size width x height, mask is of size width x height
// launch: width and height must be multiples of the block dimensions

extern "C" __global__ void kernel_entry(float* seismic_slice, char* mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;
    seismic_slice[index] *= mask[index];
}
