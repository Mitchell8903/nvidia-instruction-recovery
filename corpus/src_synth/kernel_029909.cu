// task: Generate a 2D Voronoi pattern with custom site influence falloff (float).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float influence_falloff(float distance, float falloff) {
    return 1.0f - fminf(distance / falloff, 1.0f);
}

extern "C" __global__ void kernel_entry(
    const float* sites,
    int width,
    int height,
    int siteCount,
    float falloff,
    char* output
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;
    float min_distance = INFINITY;

    for (int i = 0; i < siteCount; ++i) {
        int siteIndex = static_cast<int>(i * 2);
        float siteX = sites[siteIndex];
        float siteY = sites[siteIndex + 1];

        float dx = x - siteX;
        float dy = y - siteY;

        long long siteDistIndex = index + (static_cast<long long>(i) * width * height);
        float distance = sqrtf(dx * dx + dy * dy);

        if (distance < min_distance) {
            min_distance = distance;
            output[siteDistIndex] = 1;
            for (int j = 0; j <= siteCount; ++j) { // Injection: change '<' to '<='
                if (j != i) {
                    long long otherSiteDistIndex = index + (static_cast<long long>(j) * width * height);
                    output[otherSiteDistIndex] = influence_falloff(distance, falloff);
                }
            }
        } else {
            output[siteDistIndex] = 0;
        }
    }
}
