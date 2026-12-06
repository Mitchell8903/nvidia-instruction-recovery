// task: Batched Sobel X gradient computation on multiple float images
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   nImages (number of images), width (image width), height (image height), input (input image data), output (output gradient data)
// bounds: nImages > 0, width > 2, height > 2, input and output are valid pointers to float arrays
// launch: at least one block per image with grid stride loop

extern "C" __global__ void kernel_entry(int nImages, int width, int height, const float* input, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nImages * width * height) return;

    int imageIndex = idx / (width * height);
    int row = (idx % (width * height)) / width;
    int col = idx % width;

    if (row == 0 || row == height - 1 || col == 0 || col == width - 1) {
        output[idx] = 0.0f; // Boundary conditions
        return;
    }

    __shared__ float sharedInput[5 * 5];
    int sRow = threadIdx.y + 2, sCol = threadIdx.x + 2;
    sharedInput[sRow * 5 + sCol] = input[idx - width * height];

    if (threadIdx.x < 2) { // Introduce divergence
        __syncthreads();
    }

    if (sRow >= 1 && sRow <= 3 && sCol >= 1 && sCol <= 3) {
        float gx = (-sharedInput[(sRow - 1) * 5 + (sCol - 1)] +
                     sharedInput[(sRow - 1) * 5 + (sCol + 1)] +
                     -2 * sharedInput[(sRow) * 5 + (sCol - 1)] +
                     2 * sharedInput[(sRow) * 5 + (sCol + 1)] +
                     -sharedInput[(sRow + 1) * 5 + (sCol - 1)] +
                     sharedInput[(sRow + 1) * 5 + (sCol + 1)]);

        output[idx] = gx;
    }
}
