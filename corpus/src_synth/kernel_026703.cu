// task: Apply 2D Daubechies D2 wavelet transform on 64x64 float image (2 levels)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, float* output_image2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 64 && y < 64) {
        // First level transform
        int idx = y * 64 + x;
        float a1 = input_image[idx];
        float b1 = input_image[idx + 32];

        output_image[y / 2 * 32 + x / 2] = (a1 + b1) * sqrt(0.5);
        output_image[(y / 2 + 16) * 32 + x / 2] = (a1 - b1) * sqrt(0.5);

        // Second level transform
        idx = y / 2 * 32 + x / 2;
        a1 = output_image[idx];
        b1 = output_image[idx + 16];

        output_image2[y / 4 * 16 + x / 4] = (a1 + b1) * sqrt(0.5);
        output_image2[(y / 4 + 8) * 16 + x / 4 + 1] = (a1 - b1) * sqrt(0.5); // Out-of-bounds write
    }
}
