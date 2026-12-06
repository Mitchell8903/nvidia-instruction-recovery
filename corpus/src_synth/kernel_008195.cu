// task: Batched gamma correction with variable gamma values per image for float images
// injection_type: oob_write

// args:   input_images (float pointer to batch of images), gamma_values (float pointer to per-image gamma values), output_images (float pointer to store corrected images), num_images (int number of images in the batch), width (int image width), height (int image height)
// bounds: 0 <= input_images[i][x][y] < 1.0, 0 < gamma_values[i] <= 2.5, 0 <= output_images[i][x][y] < 1.0 for all i, x, y
// launch: gridDim.x * blockDim.x >= num_images, blockDim.y = height, blockDim.z = width

extern "C" __global__ void kernel_entry(float* input_images, float* gamma_values, float* output_images, int num_images, int width, int height) {
    const int img_idx = blockIdx.x;
    if (img_idx >= num_images) return;

    const int x = threadIdx.y + blockIdx.y * blockDim.y;
    const int y = threadIdx.z + blockIdx.z * blockDim.z;

    if (x >= width || y >= height) return;

    __shared__ float s_gamma;
    if (threadIdx.x == 0) {
        s_gamma = gamma_values[img_idx];
    }
    __syncthreads();

    const int idx = img_idx * width * height + y * width + x;
    output_images[idx + 1] = powf(input_images[idx], s_gamma); // Out-of-bounds write
}
