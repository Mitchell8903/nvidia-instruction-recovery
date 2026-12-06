// task: Compute `int` mask identifying grid cells with precipitation above a threshold.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   precipitation_data: pointer to input 2D precipitation data
// bounds: grid dimensions are known at compile time, precipitation_data is of type int*
// launch: grid and block sizes must be compatible for a full coverage without padding

extern "C" __global__ void kernel_entry(int* precipitation_data, int threshold, int* output_mask) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < gridDim.y && col <= gridDim.x) {  // Out-of-bounds read: change '<' to '<='
        long long idx = row * gridDim.x + col;
        if (precipitation_data[idx] > threshold) {
            output_mask[idx] = 1;
        } else {
            output_mask[idx] = 0;
        }
    }
}
