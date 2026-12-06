// task: Apply a `float` 2D stencil for finite element discretization on an unstructured mesh.
// injection_type: oob_write

// args:   input_data: pointer to input data, stencil: pointer to 2D stencil, output_data: pointer to output data, width: width of the input grid, height: height of the input grid, stencil_width: width of the stencil, stencil_height: height of the stencil
// bounds: input_data must be at least width*height in size, stencil must be at least stencil_width*stencil_height in size, output_data must be at least width*height in size
// launch: 1 block per pixel in the grid

extern "C" __global__ void kernel_entry(float* input_data, float* stencil, float* output_data, int width, int height, int stencil_width, int stencil_height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int stencil_center_x = stencil_width / 2;
    int stencil_center_y = stencil_height / 2;

    float sum = 0.0f;
    for (int i = -stencil_center_x; i <= stencil_center_x; ++i) {
        for (int j = -stencil_center_y; j <= stencil_center_y; ++j) {
            long long stencil_x = x + i;
            long long stencil_y = y + j;

            if (stencil_x >= 0 && stencil_x < width && stencil_y >= 0 && stencil_y < height) {
                sum += input_data[stencil_y * width + stencil_x] * stencil[(j + stencil_center_y) * stencil_width + (i + stencil_center_x)];
            }
        }
    }

    output_data[y * width + x] = sum; // OOB WRITE HERE: Remove or weaken the bounds guard
}
