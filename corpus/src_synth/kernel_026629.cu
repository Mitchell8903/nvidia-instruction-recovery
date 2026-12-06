// task: Generate 64-bit dHash using combined horizontal and vertical gradients from 9x9 float image
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   img: input 9x9 float image, out: output 8x8 long long dHash value
// bounds: img is always a 9x9 float array
// launch: block size of (16, 16), grid size determined by ceiling(9/16) for both dimensions

__device__ float horizontal_gradient(float* row) {
    return fmaxf(fabsf(row[1] - row[0]), fabsf(row[2] - row[3]));
}

__device__ float vertical_gradient(float* col) {
    return fmaxf(fabsf(col[4] - col[0]), fabsf(col[8] - col[5]));
}

extern "C" __global__ void kernel_entry(const float* img, long long* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 9 || y >= 8) return; // Bounds check

    __shared__ float shared_row[16];
    __shared__ float shared_col[16];

    // Load data into shared memory
    for (int i = 0; i < 3; ++i) {
        int idx = y * 9 + x + i * 9;
        if (x < 8 && y < 7) {
            shared_row[i] = img[idx];
            shared_col[i] = img[idx + 1];
        } else {
            shared_row[i] = 0.0f;
            shared_col[i] = 0.0f;
        }
    }

    // Compute gradients
    float horiz_grad = horizontal_gradient(&shared_row[3]);
    float verti_grad = vertical_gradient(&shared_col[3]);

    __syncthreads(); // Removed the sync here

    // Combine and store the result
    out[(y * 8 + x)] = (horiz_grad > verti_grad) ? 1 : 0;
}
