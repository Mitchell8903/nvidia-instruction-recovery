// task: Batched thresholding with global threshold for float images
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float threshold, int width, int height, int batch) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * batch) {
        int batch_idx = idx / (width * height);
        int pixel_idx = idx % (width * height);
        output[idx] = input[idx] > threshold ? input[idx] : 0.0f; // Removed __syncthreads()
    }
}
