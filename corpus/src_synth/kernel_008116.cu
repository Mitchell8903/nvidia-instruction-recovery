// task: Apply 3x3 Median filter using warp-level sort for neighborhood (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float pointer to input image, output: float pointer to output image, width: int width of the image, height: int height of the image
// bounds: width and height must be multiples of 16 for grid-stride loops
// launch: (width + 15) / 16 * (height + 15) / 16 blocks of (16, 16) threads

__device__ float warpMedian(float* data, int idx) {
    __shared__ float shared[9];
    shared[idx] = data[idx];
    if (threadIdx.x < 9) { __syncthreads(); } // Divergent thread barrier
    float arr[9];
    arr[0] = shared[0]; arr[1] = shared[1]; arr[2] = shared[2];
    arr[3] = shared[3]; arr[4] = shared[4]; arr[5] = shared[5];
    arr[6] = shared[6]; arr[7] = shared[7]; arr[8] = shared[8];

    if (threadIdx.x < 9) { __syncthreads(); } // Divergent thread barrier
    float sorted[9];
    for (int i = 0; i < 9; ++i) {
        for (int j = i + 1; j < 9; ++j) {
            if (arr[i] > arr[j]) {
                float temp = arr[i];
                arr[i] = arr[j];
                arr[j] = temp;
            }
        }
    }

    return arr[4];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        const int offsets[] = {-16, -15, -14, -1, 0, 1, 15, 16};
        float neighborhood[9];
        for (int i = 0; i < 9; ++i) {
            int nx = x + offsets[i] % width;
            int ny = y + offsets[i] / width;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                neighborhood[i] = input[ny * width + nx];
            } else {
                neighborhood[i] = __int_as_float(0x7f800000); // NaN
            }
        }

        float median = warpMedian(neighborhood, 4);
        output[idx] = median;
    }
}
