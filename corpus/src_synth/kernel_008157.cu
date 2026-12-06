// task: Apply 3x3 Gaussian blur to float image with specific output stride
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to input image data (float)
//         output: Pointer to output image data (float)
//         width: Width of the image (int)
//         height: Height of the image (int)
//         stride_in: Stride of the input image (int)
//         stride_out: Stride of the output image (int)
// bounds: 0 <= x < width
//          0 <= y < height
// launch: gridDim.x = ceil(width / blockDim.x)
//         gridDim.y = ceil(height / blockDim.y)
//         blockDim.x * blockDim.y >= width
//         blockDim.x * blockDim.y >= height

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x / sigma, 2));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int stride_in, int stride_out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float sum = 0.0f;
        float weight_sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int xx = x + i;
                int yy = y + j;
                if (xx >= 0 && xx < width && yy >= 0 && yy < height) {
                    float value = input[yy * stride_in + xx];
                    float weight = gaussian(i, 1.0f) * gaussian(j, 1.0f);
                    sum += value * weight;
                    weight_sum += weight;
                }
            }
        }

        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output[y * stride_out + x] = sum / weight_sum;
    }
}
