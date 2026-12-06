// task: Apply a color inversion to observation frames (int8)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   obs_frames: input observation frames as int8_t pointers
// bounds: gridDim.x * blockDim.x equals the number of frames, each frame is a 2D array with width and height
// launch: min(1024, (width * height) / (gridDim.x * blockDim.x)) for each block
extern "C" __global__ void kernel_entry(int8_t* obs_frames, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) { // Modified to introduce OOB write
        obs_frames[idx] = -obs_frames[idx];
    }
}
