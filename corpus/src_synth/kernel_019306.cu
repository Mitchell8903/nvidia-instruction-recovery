// task: Disparity map consistency check with threshold (int16, abs(D_L-D_R) < T)
// injection_type: safe

#include <cuda_runtime.h>

// args:   D_L: left disparity map, D_R: right disparity map, T: threshold, output: 0 if consistent, -1 otherwise
// bounds: width and height are positive integers
// launch: grid stride loop with (width, height) blocks

__device__ int clamp(int value, int min_value, int max_value) {
    return value < min_value ? min_value : (value > max_value ? max_value : value);
}

extern "C" __global__ void kernel_entry(const short* D_L, const short* D_R, short T, short* output) {
    int width = gridDim.x * blockDim.x;
    int height = gridDim.y * blockDim.y;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int D_L_val = D_L[y * width + x];
        int D_R_val = D_R[y * width + x];

        if (D_L_val != -1 && D_R_val != -1) {
            short diff = abs(D_L_val - D_R_val);
            output[y * width + x] = (diff < T) ? 0 : -1;
        } else {
            output[y * width + x] = -1; // Invalid disparity values
        }
    }
}
