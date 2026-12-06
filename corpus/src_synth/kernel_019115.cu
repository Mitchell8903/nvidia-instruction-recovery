// task: Compute patch difference (SAD, float)
// injection_type: divergent_thread

// args:   src1: input image 1, src2: input image 2, dst: output difference map, patchSize: size of the patch, width: width of the images, height: height of the images
// bounds: src1 and src2 must have dimensions [height * width], dst must have dimensions [height * width - (patchSize - 1) * (width + height)], width >= patchSize, height >= patchSize
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* src1, float* src2, float* dst, int patchSize, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width - patchSize + 1 || y >= height - patchSize + 1) return;

    float sad = 0.0f;
    for (int i = 0; i < patchSize; ++i) {
        for (int j = 0; j < patchSize; ++j) {
            int idx1 = (y + i) * width + x + j;
            int idx2 = (y + i) * width + x + j;
            sad += fabsf(src1[idx1] - src2[idx2]);
        }
    }

    if (threadIdx.x < patchSize) __syncthreads(); // Introduce barrier divergence

    dst[(y * (width - patchSize + 1)) + x] = sad / (patchSize * patchSize);
}
