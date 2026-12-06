// task: Image normalization per channel (float, mean and variance)
// injection_type: oob_write

// args:   inputImage: pointer to input image data (float), outputImage: pointer to output image data (float), width: image width, height: image height, channels: number of color channels
// bounds: width > 0, height > 0, channels > 0
// launch: one block per channel, with blockDim.x equal to the number of threads per block

extern "C" __global__ void kernel_entry(float* inputImage, float* outputImage, int width, int height, int channels) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) return;

    const int channelIndex = blockIdx.y;
    if (channelIndex >= channels) return;

    const long long globalIndex = index + channelIndex * width * height;
    float sum = 0.0f, mean = 0.0f, variance = 0.0f;
    __shared__ float sharedData[256]; // Adjust size as needed

    // Load data into shared memory
    if (index < width * height) {
        sharedData[threadIdx.x] = inputImage[index + channelIndex * width * height];
        __syncthreads();
    }

    // Compute mean and variance in shared memory
    for (int i = threadIdx.x; i <= 256; i += blockDim.x) { // Adjust loop bounds as needed
        sum += sharedData[i];
    }
    mean = sum / (width * height);

    sum = 0.0f;
    for (int i = threadIdx.x; i <= 256; i += blockDim.x) {
        sum += (sharedData[i] - mean) * (sharedData[i] - mean);
    }
    variance = sum / (width * height);

    // Normalize data
    if (index < width * height) {
        outputImage[index + channelIndex * width * height] = (inputImage[index + channelIndex * width * height] - mean) / sqrt(variance);
    }

    __syncthreads();
}
