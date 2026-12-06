// task: Fetch material roughness from texture memory (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float fetch_roughness(float* tex, int width, int height, int x, int y) {
    int idx = y * width + x;
    if (x >= 0 && x < width && y >= 0 && y < height) {
        return tex[idx];
    } else {
        return 0.0f; // or handle out-of-bounds as needed
    }
}

extern "C" __global__ void kernel_entry(float* output, float* input_tex, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float roughness = fetch_roughness(input_tex, width, height, x, y);
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads(); // Barrier inside the branch
        }
        output[y * width + x] = roughness;
    }
}
