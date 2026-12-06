// task: Compute morphological skeletonization on a binary 2D image (int8)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ int8_t sharedInput[16][16];
    int sharedX = threadIdx.x % 16;
    int sharedY = threadIdx.y % 16;

    // Load input to shared memory
    sharedInput[sharedY][sharedX] = (x < width && y < height) ? input[y * width + x] : 0;
    __syncthreads();

    // Apply morphological skeletonization logic
    if (sharedX > 0 && sharedY > 0 && sharedX < 15 && sharedY < 15) {
        int8_t pixel = sharedInput[sharedY][sharedX];
        bool isSkel = false;
        if (pixel == 1) {
            isSkel = !(sharedInput[sharedY - 1][sharedX] + 
                        sharedInput[sharedY + 1][sharedX] + 
                        sharedInput[sharedY][sharedX - 1] + 
                        sharedInput[sharedY][sharedX + 1] == 4);
        }
        // WAW data race injection: plain non-atomic write instead of atomicAdd
        output[y * width + x] = isSkel ? 1 : pixel;
    } else {
        output[y * width + x] = sharedInput[sharedY][sharedX];
    }

    __syncthreads();
}
