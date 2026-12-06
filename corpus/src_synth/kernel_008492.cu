// task: Compute local image entropy 7x7 window `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,        // [input]: input image data
    float* output,       // [output]: output entropy data
    int width,           // bounds: width of the input image
    int height,          // bounds: height of the input image
    float epsilon        // args: small value to prevent log(0)
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 6 && y < height - 6) {
        __shared__ float shared[49];
        long long idx = y * width + x;
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 7; ++j) {
                shared[i * 7 + j] = input[idx + i * width + j]; // Out-of-bounds READ: removed bounds check
            }
        }
        __syncthreads();

        float hist[256] = {0};
        for (int i = 0; i < 49; ++i) {
            int bin = static_cast<int>(shared[i] / epsilon);
            atomicAdd(&hist[bin], 1.0f);
        }
        __syncthreads();

        float entropy = 0.0f;
        for (int i = 0; i < 256; ++i) {
            if (hist[i] > 0) {
                entropy -= hist[i] * log(hist[i] / 49.0f);
            }
        }

        output[y * width + x] = entropy;
    }
}
