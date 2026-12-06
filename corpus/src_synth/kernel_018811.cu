// task: Compute shape convexity for a labeled region (`float` output)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input image data, width: image width, height: image height, label: target label
// bounds: data is at least width * height in size, width and height are positive integers, label is a valid pixel value
// launch: grid-stride loop, launch with at least one block

__device__ float calculateConvexity(float* __restrict__ data, long long width, long long height, int label) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float pixelValue = data[y * width + x];
        if (pixelValue == label) {
            int neighbors = 0;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    long long nx = x + dx, ny = y + dy;
                    if ((nx != x || ny != y) && nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        if (data[ny * width + nx] == label) {
                            neighbors++;
                        }
                    }
                }
            }
            return static_cast<float>(neighbors);
        }
    }

    return -1.0f;
}

extern "C" __global__ void kernel_entry(float* data, long long width, long long height, int label, float* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < width * height) {
        // Injected WAW race: remove atomicAdd and replace with plain write
        output[index] = calculateConvexity(data, width, height, label);
        output[index] = calculateConvexity(data, width, height, label); // Duplicate call to introduce WAW race
    }
}
