// task: Apply a 2D land-sea mask to zero out ocean values of a land variable (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   land_var: input/output variable to be masked, mask: 2D mask array, width: width of the arrays, height: height of the arrays
// bounds: width > 0, height > 0, land_var and mask are allocated with dimensions [width][height]
// launch: at least one block per row, threads per block >= width

extern "C" __global__ void kernel_entry(float* land_var, const char* mask, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;

    if (x < width && y < height) {
        long long index = y * static_cast<long long>(width) + x;
        land_var[index] = 0.0f; // Removed __syncthreads() here
        if (!mask[index]) {      // Moved __syncthreads() to before this line
            land_var[index] = 0.0f;
        }
    }
}
