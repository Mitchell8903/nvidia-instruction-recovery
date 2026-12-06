// task: Apply 2D Haar wavelet transform on 16x16 float image (single level, in-place, warp-per-row)
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(float* img, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < 16) {
        float a = img[x];
        float b = img[stride + x];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // divergent barrier
        img[x] = (a + b) / 2.0f; // horizontal pass
        img[stride + x] = (b - a) / 2.0f;
    }
}
