// task: ART backprojection, float, with adaptive step size and normalization
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weight = 1.0f;
        long long index = static_cast<long long>(y) * width + x;
        for (int z = 0; z < depth; ++z) {
            if (index >= 0 && index < width * height) {
                sum += input[index] * weight;
                weight *= 0.5f;
            }
            index -= width * height / 2;
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output[y * width + x] = sum / (1.0f - pow(0.5f, depth));
    }
}
