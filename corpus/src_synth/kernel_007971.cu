// task: Compute Scharr Y gradient for float image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img_in: input image of floats, WxH layout, row-major order
// bounds: img_in must be at least W x H in size
// launch: 1D launch with gridDim.x = (W + blockDim.x - 1) / blockDim.x, blockDim.x = any power of 2 <= warp_size

__device__ float scharr_y(float* img_in, int w, int h, int i, int j) {
    __shared__ float shared[3][3];
    
    // Bounds check
    if (i >= 0 && i < w && j >= 0 && j < h) {
        shared[1][1] = img_in[j * w + i];
        
        if (i > 0) shared[1][0] = img_in[j * w + i - 1];
        else       shared[1][0] = img_in[j * w + i]; // Boundary condition
        
        if (i < w - 1) shared[1][2] = img_in[j * w + i + 1];
        else           shared[1][2] = img_in[j * w + i]; // Boundary condition
        
        if (j > 0) {
            shared[0][1] = img_in[(j - 1) * w + i];
            if (i > 0)     shared[0][0] = img_in[(j - 1) * w + i - 1];
            else           shared[0][0] = img_in[(j - 1) * w + i]; // Boundary condition
        } else {
            shared[0][1] = shared[1][1]; // Boundary condition
            shared[0][0] = shared[1][0]; // Boundary condition
        }
        
        if (j < h - 1) {
            shared[2][1] = img_in[(j + 1) * w + i];
            if (i > 0)     shared[2][0] = img_in[(j + 1) * w + i - 1];
            else           shared[2][0] = img_in[(j + 1) * w + i]; // Boundary condition
        } else {
            shared[2][1] = shared[1][1]; // Boundary condition
            shared[2][0] = shared[1][0]; // Boundary condition
        }
    } else {
        shared[1][1] = 0.0f;
        shared[1][0] = 0.0f;
        shared[1][2] = 0.0f;
        shared[0][1] = 0.0f;
        shared[0][0] = 0.0f;
        shared[2][1] = 0.0f;
        shared[2][0] = 0.0f;
    }
    
    __syncthreads();
    
    float Gx = -3 * (shared[0][0] + 3 * shared[2][0])
                - 10 * shared[0][1]
                - 9 * shared[2][1]
                - 3 * (shared[0][2] + 3 * shared[2][2]);
    
    float Gy = -3 * (shared[0][1] + 3 * shared[2][1])
                - 10 * shared[1][0]
                - 9 * shared[1][2]
                - 3 * (shared[0][0] + 3 * shared[2][0]);
    
    return Gy;
}

extern "C" __global__ void kernel_entry(float* img_out, float* img_in, int w, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w * h) {
        int j = i / w;
        img_out[i] = scharr_y(img_in, w, h, i % w, j);
    }
}
