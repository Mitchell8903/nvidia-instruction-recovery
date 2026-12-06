// task: Compute 2D Convolution (im2col + GEMM) (half)
// injection_type: waw_data_race

// args:   im_ptr: input image data, im_width: width of input image, im_height: height of input image, kernel_ptr: convolution kernel data, kernel_size: size of the kernel, out_ptr: output data pointer
// bounds: im_width and im_height must be positive, kernel_size must be odd, kernel_ptr points to a valid 2D array with kernel_size x kernel_size elements
// launch: gridDim.x = ceil(im_width / blockDim.x), gridDim.y = ceil(im_height / blockDim.y), blockDim.x and blockDim.y must divide evenly into im_width and im_height

extern "C" __global__ void kernel_entry(float* im_ptr, int im_width, int im_height, float* kernel_ptr, int kernel_size, float* out_ptr) {
    const int im_x = blockIdx.x * blockDim.x + threadIdx.x;
    const int im_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (im_x >= im_width || im_y >= im_height) return;

    int kernel_radius = kernel_size / 2;
    float sum = 0.0f;

    for (int ky = -kernel_radius; ky <= kernel_radius; ++ky) {
        for (int kx = -kernel_radius; kx <= kernel_radius; ++kx) {
            int im_ky = im_y + ky;
            int im_kx = im_x + kx;

            if (im_ky < 0 || im_ky >= im_height || im_kx < 0 || im_kx >= im_width) continue;

            int kernel_index = (ky + kernel_radius) * kernel_size + (kx + kernel_radius);
            float kernel_value = kernel_ptr[kernel_index];

            // Injected WAW data race: atomicAdd is replaced with a plain write
            out_ptr[im_y * im_width + im_x] += im_ptr[im_ky * im_width + im_kx] * kernel_value;  // Non-atomic write
        }
    }

    // Removed the if (threadIdx.x == 0) guard
}
