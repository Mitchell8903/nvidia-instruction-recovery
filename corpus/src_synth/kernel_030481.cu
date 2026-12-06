// task: CEM 3D interpolation tricubic (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Tricubic interpolation
    const float x1 = floorf(x);
    const float y1 = floorf(y);
    const float z1 = floorf(z);
    const float dx = x - x1;
    const float dy = y - y1;
    const float dz = z - z1;

    float v000, v001, v010, v011, v100, v101, v110, v111;
    if (x1 >= 0 && x1 < width - 1 &&
        y1 >= 0 && y1 < height - 1 &&
        z1 >= 0 && z1 < depth - 1) {
        v000 = input[(int)x1 + ((int)y1) * width + ((int)z1) * width * height];
        v001 = input[(int)x1 + ((int)y1 + 1) * width + ((int)z1) * width * height];
        v010 = input[(int)x1 + ((int)y1) * width + ((int)z1 + 1) * width * height];
        v011 = input[(int)x1 + ((int)y1 + 1) * width + ((int)z1 + 1) * width * height];
        v100 = input[(int)x1 + 1 + ((int)y1) * width + ((int)z1) * width * height];
        v101 = input[(int)x1 + 1 + ((int)y1 + 1) * width + ((int)z1) * width * height];
        v110 = input[(int)x1 + 1 + ((int)y1) * width + ((int)z1 + 1) * width * height];
        v111 = input[(int)x1 + 1 + ((int)y1 + 1) * width + ((int)z1 + 1) * width * height];
    } else {
        // Handle boundary conditions
        v000 = 0.0f;
        v001 = 0.0f;
        v010 = 0.0f;
        v011 = 0.0f;
        v100 = 0.0f;
        v101 = 0.0f;
        v110 = 0.0f;
        v111 = 0.0f;
    }

    // Tricubic interpolation formula
    const float xw0 = (v100 - v000) * dx + v000;
    const float xw1 = (v101 - v001) * dx + v001;
    const float xw2 = (v110 - v010) * dx + v010;
    const float xw3 = (v111 - v011) * dx + v011;

    const float yw0 = (xw1 - xw0) * dy + xw0;
    const float yw1 = (xw3 - xw2) * dy + xw2;

    const float w = (yw1 - yw0) * dz + yw0;

    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent barrier

    output[(int)x + ((int)y) * width + ((int)z) * width * height] = w;
}
