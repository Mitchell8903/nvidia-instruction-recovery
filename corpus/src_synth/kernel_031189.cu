// task: Denoise a 3D seismic volume using a Non-Local Means (NLM) filter, single precision, shared memory for patches
// injection_type: safe

// args:   inVol: input volume, outVol: output volume, patchSize: size of the NLM patch, searchRadius: radius around the target pixel to consider
// bounds: inVol and outVol are 3D volumes of the same dimensions, patchSize is odd, searchRadius is non-negative
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= depth

#include <cuda_runtime.h>

#define PATCH_SIZE 3
#define SEARCH_RADIUS 1

__device__ float calcNLMWeight(float targetPixel, float neighborPixel, float* patch) {
    float diff = targetPixel - neighborPixel;
    float weight = exp(-diff * diff);
    return weight;
}

extern "C" __global__ void kernel_entry(float* inVol, float* outVol, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ float patch[PATCH_SIZE * PATCH_SIZE * PATCH_SIZE];
    int patchIdx = 0;

    // Load patch into shared memory
    for (int dx = -SEARCH_RADIUS; dx <= SEARCH_RADIUS; ++dx) {
        for (int dy = -SEARCH_RADIUS; dy <= SEARCH_RADIUS; ++dy) {
            for (int dz = -SEARCH_RADIUS; dz <= SEARCH_RADIUS; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    patch[patchIdx++] = inVol[nz * width * height + ny * width + nx];
                } else {
                    patch[patchIdx++] = 0.0f; // Boundary condition
                }
            }
        }
    }

    __syncthreads();

    float targetPixel = inVol[z * width * height + y * width + x];
    float sumWeightedValues = 0.0f;
    float sumWeights = 0.0f;

    // Calculate NLM filter value
    for (int dx = -SEARCH_RADIUS; dx <= SEARCH_RADIUS; ++dx) {
        for (int dy = -SEARCH_RADIUS; dy <= SEARCH_RADIUS; ++dy) {
            for (int dz = -SEARCH_RADIUS; dz <= SEARCH_RADIUS; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    float neighborPixel = inVol[nz * width * height + ny * width + nx];
                    float weight = calcNLMWeight(targetPixel, neighborPixel, patch);
                    sumWeightedValues += neighborPixel * weight;
                    sumWeights += weight;
                }
            }
        }
    }

    outVol[z * width * height + y * width + x] = sumWeightedValues / sumWeights;
}
