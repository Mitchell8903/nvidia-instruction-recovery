// task: Apply radial distortion correction (float, barrel distortion model)
// injection_type: divergent_thread

// args:   input_image: pointer to the input image pixels (float)
// bounds: 0 <= x < width, 0 <= y < height; output_image is same dimensions as input_image
// launch: gridSize = ((width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y); 
extern "C" __global__ void kernel_entry(float *input_image, float *output_image, int width, int height, float k1) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate normalized coordinates
    float nx = 2.0f * x / width - 1.0f;
    float ny = 2.0f * y / height - 1.0f;

    // Apply barrel distortion correction
    float r2 = nx * nx + ny * ny;
    float factor = 1.0f + k1 * r2;
    float corrected_nx = nx * factor;
    float corrected_ny = ny * factor;

    // Map back to pixel coordinates
    int corrected_x = (corrected_nx / 2.0f + 0.5f) * width;
    int corrected_y = (corrected_ny / 2.0f + 0.5f) * height;

    // Bounds check for output image access
    if (corrected_x >= 0 && corrected_x < width && corrected_y >= 0 && corrected_y < height) {
        // Calculate source index and copy pixel value
        int src_index = y * width + x;
        int dst_index = corrected_y * width + corrected_x;
        output_image[dst_index] = input_image[src_index];
    } else if (threadIdx.x % 2 == 0) { // Injected barrier-divergence bug
        __syncthreads(); // Only threads with even threadIdx.x reach this barrier
    }
}
