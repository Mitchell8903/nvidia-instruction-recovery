// task: Compute 3D integral of $f(x,y,z)=\log(x+y+z+1)$ using LCG RNG, per-thread state, and Kahan summation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   int width, height, depth - dimensions of the grid
// bounds: width, height, depth > 0
// launch: (width+15)/16 * (height+15)/16 * (depth+15)/16 blocks per grid

__device__ float kahanSum(float* data, int n) {
    float sum = 0.0f;
    float c = 0.0f;
    for (int i = 0; i < n; ++i) {
        float y = data[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int width, int height, int depth, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    long long i = static_cast<long long>(blockIdx.y) * blockDim.y + threadIdx.y;
    i *= static_cast<long long>(width);
    i += idx;

    long long j = static_cast<long long>(i / width);
    i -= j * width;

    float x = (static_cast<float>(i % width) + 1.0f) / width;
    float y = (static_cast<float>(j % height) + 1.0f) / height;
    float z = (static_cast<float>(idx / (width * height)) + 1.0f) / depth;

    result[idx] = log(x + y + z + 1.0f); // Removed __syncthreads()
}
