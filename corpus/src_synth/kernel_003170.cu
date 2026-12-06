// task: Trace volumetric light path through a constant medium (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   density: input float array, grid dimensions: dim3, number of rays: int, output buffer for traced values: float*
// bounds: density has dimensions x, y, z; rays start and end within these bounds
// launch: 1 block per ray, each thread traces a single light path

extern "C" __global__ void kernel_entry(float* density, dim3 gridDim, int numRays, float* output) {
    long long rayIdx = blockIdx.x + threadIdx.x;
    if (rayIdx >= numRays) return;

    float xStart, yStart, zStart, xEnd, yEnd, zEnd;
    // Assume these are set by host code and within bounds

    float densitySum = 0.0f;
    for (long long t = 0; t < gridDim.x * gridDim.y * gridDim.z; ++t) {
        float x = xStart + ((xEnd - xStart) / (float)(gridDim.x - 1)) * ((t % gridDim.x));
        float y = yStart + ((yEnd - yStart) / (float)(gridDim.y - 1)) * ((t / gridDim.x) % gridDim.y);
        float z = zStart + ((zEnd - zStart) / (float)(gridDim.z - 1)) * (t / (gridDim.x * gridDim.y));
        if (x < 0.0f || x >= gridDim.x || y < 0.0f || y >= gridDim.y || z < 0.0f || z >= gridDim.z) continue;

        // Inject WAW data race by removing the atomicAdd
        densitySum += density[(long long)x + ((long long)y * gridDim.x) + ((long long)z * gridDim.x * gridDim.y)];
    }

    // Inject WAW data race by removing the if (threadIdx.x == 0) guard
    output[rayIdx] = densitySum / (gridDim.x * gridDim.y * gridDim.z);
}
