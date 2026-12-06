// task: 2D forward Db2 DWT using texture memory for input image (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_in: input image in global memory, width: image width, height: image height
// bounds: width and height must be powers of 2
// launch: grid stride loop with dimensions (height/2, width/2, 1)
extern "C" __global__ void kernel_entry(float* d_out, float* d_in, int width, int height) {
    const int idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int idy = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= height / 2 || idy >= width / 2) return;

    __shared__ float s_data[4];

    // Load data into shared memory
    s_data[0] = d_in[(idy << 1) + idx];
    s_data[1] = d_in[((idy << 1) + idx) + (width)];
    s_data[2] = d_in[(idy << 1) + idx + width];
    s_data[3] = d_in[(idy << 1) + idx + (width * 2)];

    __syncthreads();

    // Perform DWT
    float a0 = (s_data[0] + s_data[3]) / 2.0f;
    float a1 = (s_data[0] - s_data[3]) / 2.0f;
    float d0 = (s_data[1] + s_data[2]) / 2.0f;
    float d1 = (s_data[1] - s_data[2]) / 2.0f;

    // Store results in global memory
    d_out[(idy * (width / 2) + idy) * (width / 4) + idy * 2 + idy] = a0;
    d_out[(idy * (width / 2) + idy) * (width / 4) + idy * 2 + idy + 1] = d0;
    d_out[(idy * (width / 2) + idy) * (width / 4) + idy * 2 + idy + width / 4] = a1;
    d_out[(idy * (width / 2) + idy) * (width / 4) + idy * 2 + idy + width / 4 + 1] = d1; // Out of bounds write
}
