// task: Mask generation for general padding (boolean mask)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: Input data array
//         output_mask: Output boolean mask array
//         width: Width of the input data array
//         height: Height of the input data array
// bounds: input_data is at least width*height elements, output_mask is at least width*height elements
// launch: grid-stride loop over the entire 2D array

__device__ bool within_bounds(int x, int y, int width, int height) {
    return (x >= 0 && x < width) && (y >= 0 && y < height);
}

extern "C" __global__ void kernel_entry(char* input_data, char* output_mask, int width, int height, int padding_size) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize mask to false
    bool is_in_bounds = within_bounds(col - padding_size, row - padding_size, width, height);

    // Write the result to the output mask
    if (is_in_bounds) {
        output_mask[row * width + col] = 1;
    } else {
        output_mask[row * width + col + 1];  // Out-of-bounds write: col + 1 instead of col
    }
}
