// task: 3D image volume gaussian blur (float, separable convolution, shared memory)
// injection_type: oob_read

#include <cuda_runtime.h>

#define FILTER_SIZE 5

__device__ float gaussian(float x) {
    return exp(-x * x / 2.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth, int pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float sum = 0.0f;
    for (int fx = -FILTER_SIZE / 2; fx <= FILTER_SIZE / 2; ++fx) {
        int nx = x + fx;
        if (nx < 0 || nx >= width) continue;

        const float* row = input + z * pitch + y * pitch + nx;
        for (int fy = -FILTER_SIZE / 2; fy <= FILTER_SIZE / 2; ++fy) {
            int ny = y + fy;
            if (ny < 0 || ny >= height) continue;

            const float* val = row + fy * pitch;
            for (int fz = -FILTER_SIZE / 2; fz <= FILTER_SIZE / 2; ++fz) {
                int nz = z + fz;
                if (nz < 0 || nz >= depth) continue;

                sum += val[fz + 1] * gaussian(fx) * gaussian(fy) * gaussian(fz); // Injected oob_read here
            }
        }
    }

    output[z * pitch + y * pitch + x] = sum / powf(2.0f * M_PI, 3.0f) * (FILTER_SIZE / 2);
}
