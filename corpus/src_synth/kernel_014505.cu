// task: Compute standard deviation of wavelet coefficients for each 2D subband (float)
// injection_type: oob_write

// args:   data: input wavelet coefficients, 2D array, float type; width: width of the subband, int type; height: height of the subband, int type; result: output standard deviation, float pointer
// bounds: width and height are positive integers; data is a valid 2D array with dimensions [height][width]
// launch: grid size (1,1), block size (blockDim.x, blockDim.y)

extern "C" __global__ void kernel_entry(float* data, int width, int height, float* result) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    float sumSq = 0.0f;
    int count = 0;

    for (int i = 0; i < height; ++i) {
        for (int j = 0; j <= width; ++j) { // oob write here
            const int idx = y * width + x;
            sum += data[idx];
            sumSq += data[idx] * data[idx];
            count++;
        }
    }

    __shared__ float sharedSum[16][16];
    __shared__ float sharedSumSq[16][16];

    if (threadIdx.x < 16 && threadIdx.y < 16) {
        sharedSum[threadIdx.y][threadIdx.x] = sum;
        sharedSumSq[threadIdx.y][threadIdx.x] = sumSq;
        __syncthreads();
    }

    float blockSum = 0.0f;
    float blockSumSq = 0.0f;

    for (int i = 0; i < blockDim.y; ++i) {
        blockSum += sharedSum[i][threadIdx.x];
        blockSumSq += sharedSumSq[i][threadIdx.x];
    }

    __shared__ float totalSum[16];
    __shared__ float totalSumSq[16];

    if (threadIdx.x < blockDim.y) {
        totalSum[threadIdx.x] = blockSum;
        totalSumSq[threadIdx.x] = blockSumSq;
        __syncthreads();
    }

    float globalSum = 0.0f;
    float globalSumSq = 0.0f;

    if (threadIdx.x == 0) {
        for (int i = 0; i < blockDim.y; ++i) {
            globalSum += totalSum[i];
            globalSumSq += totalSumSq[i];
        }
    }

    __syncthreads();

    float mean = globalSum / (width * height);
    float variance = (globalSumSq - globalSum * globalSum / (width * height)) / (width * height);

    result[y * width + x] = sqrtf(variance);
}
