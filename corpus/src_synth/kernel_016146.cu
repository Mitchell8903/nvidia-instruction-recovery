// task: Compute 2D spatial average of a field over arbitrary polygonal regions using atomic contributions (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   field: input float field, vertices: array of x,y pairs for polygon vertices, numVertices: number of vertices in polygon, result: output average value
// bounds: field has dimensions width and height, vertices are within [0, width) and [0, height)
// launch: grid-stride loop over each pixel, block size should be at least 1x1

__device__ float interpolate(float x, float y, float x1, float y1, float x2, float y2) {
    return (x - x1) * (y2 - y1) / (x2 - x1) + y1;
}

extern "C" __global__ void kernel_entry(const float* field, const int* vertices, int numVertices, int width, int height, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float total = 0.0f;
    int count = 0;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            bool inside = false;
            for (int i = 0, j = numVertices - 1; i < numVertices; j = i++) {
                if (((vertices[i * 2] > y) != (vertices[j * 2] > y)) &&
                    (x <= (vertices[j * 2] - vertices[i * 2]) * (y - vertices[i * 2]) / (vertices[j * 2] - vertices[i * 2]) + vertices[i * 2])) {
                    inside = !inside;
                }
            }
            if (inside) {
                total += field[idx]; // Out-of-bounds read here
                ++count;
            }
        }
    }

    atomicAdd(result, total);
    __syncthreads();
}
