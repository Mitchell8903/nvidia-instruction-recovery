// task: 3D FDK pre-filter sinogram, float, shared memory for 1D convolution
// injection_type: waw_data_race

// args:   inSinogram (float*): input 2D sinogram, [width * height]
// bounds: width > 0, height > 0
// launch: gridDim.x = ceil(width / blockDim.x), blockDim.x > 0

extern "C" __global__ void kernel_entry(float* inSinogram) {
    const int width = blockDim.x;
    const int height = gridDim.x * blockDim.x;

    extern __shared__ float sharedMem[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width * height) return;

    long long idx = x;
    float value = inSinogram[idx];
    sharedMem[threadIdx.x] = value; // WAW race introduced here
    __syncthreads();

    // Apply 1D convolution filter
    int filterSize = 5; // Example filter size
    for (int i = -filterSize / 2; i <= filterSize / 2; ++i) {
        long long offset = idx + i * width;
        if (offset >= 0 && offset < width * height) {
            inSinogram[idx] += sharedMem[threadIdx.x + i];
        }
    }

    __syncthreads();
}
