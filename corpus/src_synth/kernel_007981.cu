// task: Perform 3x3 Median filter on float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - input image data (row-major), width: int - image width, height: int - image height
// bounds: width >= 3, height >= 3
// launch: (width+2)/32 * (height+2)/32

__device__ __forceinline__ float median3x3(float a, float b, float c, float d, float e, float f, float g, float h, float i) {
    __shared__ float shared[9];
    shared[0] = a; __syncthreads();
    shared[1] = b; __syncthreads();
    shared[2] = c; __syncthreads();
    shared[3] = d; __syncthreads();
    shared[4] = e; __syncthreads();
    shared[5] = f; __syncthreads();
    shared[6] = g; __syncthreads();
    shared[7] = h; __syncthreads();
    shared[8] = i; __syncthreads();

    float arr[9] = {shared[0], shared[1], shared[2], shared[3], shared[4], shared[5], shared[6], shared[7], shared[8]};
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

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x >= 0 && x < width && y >= 0 && y < height) {
        float result = median3x3(
            input[(y-1)*width + (x-1)], input[(y-1)*width + x], input[(y-1)*width + (x+1)],
            input[y*width + (x-1)],     input[y*width + x],      input[y*width + (x+1)],
            input[(y+1)*width + (x-1)], input[(y+1)*width + x],  input[(y+1)*width + (x+1)]
        );
        input[y*width + x] = result;
    }
}
