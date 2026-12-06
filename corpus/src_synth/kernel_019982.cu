// task: Compress molecular trajectory data (float to int8).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *trajectory - input trajectory data
//         char *compressed  - output compressed data
//         int num_frames    - number of frames in the trajectory
// bounds: num_frames > 0, trajectory points to valid memory, compressed points to valid memory
// launch: min_blocks = (num_frames + blockDim.x - 1) / blockDim.x, min_threads_per_block = 256

extern "C" __global__ void kernel_entry(float *trajectory, char *compressed, int num_frames) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_frames) { // Introduce oob_write by removing bounds guard
        float value = trajectory[idx];
        char compressed_value = static_cast<char>(value);
        compressed[idx] = compressed_value; // Write one past the allocated range
    }
}
