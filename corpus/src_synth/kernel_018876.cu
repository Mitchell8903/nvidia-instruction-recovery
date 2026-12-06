// task: Apply a 3D anisotropic diffusion filter (one iteration) to a `float` volume
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float laplacian(float* vol, int x, int y, int z, int width, int height, int depth, float dx2, float dy2, float dz2) {
    float result = 0.0f;
    if (x > 0 && x < width - 1) result += (vol[(z * height + y) * width + x + 1] - 2 * vol[(z * height + y) * width + x] + vol[(z * height + y) * width + x - 1]) / dx2;
    if (y > 0 && y < height - 1) result += (vol[z * height * width + (y + 1) * width + x] - 2 * vol[z * height * width + y * width + x] + vol[z * height * width + (y - 1) * width + x]) / dy2;
    if (z > 0 && z < depth - 1) result += (vol[(z + 1) * height * width + y * width + x] - 2 * vol[z * height * width + y * width + x] + vol[(z - 1) * height * width + y * width + x]) / dz2;
    return result;
}

extern "C" __global__ void kernel_entry(float* inVol, float* outVol, int width, int height, int depth, float dx2, float dy2, float dz2) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + (blockIdx.y * blockDim.y + threadIdx.y) * width + (blockIdx.z * blockDim.z + threadIdx.z) * width * height;
    if (idx < width * height * depth) {
        outVol[idx] = inVol[idx] + laplacian(inVol, idx % width, idx / width % height, idx / (width * height), width, height, depth, dx2, dy2, dz2);
    }
}
