// task: Perform 3x3 Median filter on float image using __shfl_sync for warp-level sorting
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float *input, 
    float *output, 
    int width, 
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[3*3];
    
    // Load data into shared memory with bounds checking
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                shared[(i+1)*3 + (j+1)] = input[ny * width + nx];
            } else {
                shared[(i+1)*3 + (j+1)] = 0.0f; // Boundary condition
            }
        }
    }

    // Swap the order of read and write that cause WAR race
    int idx = 4; // Index of the median in sorted array {1,2,3,4,5,6,7,8,9}
    output[y * width + x] = shared[idx]; // Write before sort

    __syncthreads();

    // Sort the data in shared memory using warp-level shfl_sync
    for (int i = 0; i < 9; ++i) {
        shared[i] = __shfl_sync(0xFFFFFFFF, shared[i], 0);
    }
}
