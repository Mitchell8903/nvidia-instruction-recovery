// task: X-ray angiography reconstruction, float, digital subtraction angiography (DSA) pixel-wise
// injection_type: oob_read

// args:   inputImage: input image data, outputImage: output image data, mask: segmentation mask, width: image width, height: image height
// bounds: width > 0, height > 0, inputImage and outputImage are of size width * height, mask is of size width * height, valid pixel values in [0, 1]
// launch: grid stride loop, block size (32x32)

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, char* mask, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float sharedInput[32][32];
    __shared__ char sharedMask[32][32];

    // Load data into shared memory
    sharedInput[threadIdx.y][threadIdx.x] = inputImage[y * width + x];  // Original line
    sharedMask[threadIdx.y][threadIdx.x] = mask[y * width + x];      // Original line
    __syncthreads();

    if (sharedMask[threadIdx.y][threadIdx.x] != 0) {
        outputImage[y * width + x] = sharedInput[threadIdx.y][threadIdx.x + 1];  // Out-of-bounds read injection
    }
}
