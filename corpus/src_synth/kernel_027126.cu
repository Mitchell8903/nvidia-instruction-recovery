// task: Calculate `float` image statistical moments for tamper detection via watermark.
// injection_type: oob_read

// args:   imgData - input image data, size - image dimensions
// bounds: size[0] > 0, size[1] > 0
// launch: (size[0]+255)/256, (size[1]+255)/256, 1

extern "C" __global__ void kernel_entry(float* imgData, int* moments, const int* size) {
    const int width = size[0];
    const int height = size[1];
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float pixelValue = imgData[idx + 1]; // OOB read here

    __shared__ float sharedSum[256];
    __syncthreads();

    int localIdx = threadIdx.x % 256;
    if (localIdx < blockDim.x) {
        sharedSum[localIdx] = 0.0f;
    }
    __syncthreads();

    atomicAdd(&sharedSum[localIdx], pixelValue);
    __syncthreads();

    if (localIdx == 0) {
        for (int i = 1; i < blockDim.x; ++i) {
            sharedSum[0] += sharedSum[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&moments[0], sharedSum[0]);
    }
}
