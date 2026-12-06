// task: Detect 3D edges (float32, volumetric Sobel operator)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_vol (input volumetric data, float32), output_vol (output volumetric data, float32)
// bounds: input_vol dimensions are positive, output_vol dimensions match input_vol
// launch: grid size matches input_vol dimensions, block size can be up to 8x8x1

extern "C" __global__ void kernel_entry(float* input_vol, float* output_vol, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float gx = 0.0f, gy = 0.0f, gz = 0.0f;

    __shared__ float s[3][3][3];

    // Load neighbors into shared memory
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;
                if (nx >= width || ny >= height || nz >= depth) s[dx+1][dy+1][dz+1] = 0.0f;
                else s[dx+1][dy+1][dz+1] = input_vol[(nz * height + ny) * width + nx];
            }
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) __syncthreads();

    // Compute Sobel filter
    gx += -s[0][0][0] - 2.0f * s[1][0][0] - s[2][0][0] +
           + s[0][2][0] + 2.0f * s[1][2][0] + s[2][2][0];
    gx += -s[0][0][1] - 2.0f * s[1][0][1] - s[2][0][1] +
           + s[0][2][1] + 2.0f * s[1][2][1] + s[2][2][1];
    gx += -s[0][0][2] - 2.0f * s[1][0][2] - s[2][0][2] +
           + s[0][2][2] + 2.0f * s[1][2][2] + s[2][2][2];

    gy += -s[0][0][0] - 2.0f * s[0][1][0] - s[0][2][0] +
           + s[2][0][0] + 2.0f * s[2][1][0] + s[2][2][0];
    gy += -s[0][0][1] - 2.0f * s[0][1][1] - s[0][2][1] +
           + s[2][0][1] + 2.0f * s[2][1][1] + s[2][2][1];
    gy += -s[0][0][2] - 2.0f * s[0][1][2] - s[0][2][2] +
           + s[2][0][2] + 2.0f * s[2][1][2] + s[2][2][2];

    gz += -s[0][0][0] - 2.0f * s[0][0][1] - s[0][0][2] +
           + s[0][2][0] + 2.0f * s[0][2][1] + s[0][2][2];
    gz += -s[1][0][0] - 2.0f * s[1][0][1] - s[1][0][2] +
           + s[1][2][0] + 2.0f * s[1][2][1] + s[1][2][2];
    gz += -s[2][0][0] - 2.0f * s[2][0][1] - s[2][0][2] +
           + s[2][2][0] + 2.0f * s[2][2][1] + s[2][2][2];

    // Store result
    output_vol[(z * height + y) * width + x] = sqrtf(gx * gx + gy * gy + gz * gz);
}
