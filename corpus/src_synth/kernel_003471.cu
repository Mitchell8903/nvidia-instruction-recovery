// task: Generate importance maps from radiance buffers (float, blur, normalize)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inRadiance: input radiance buffer, outImportance: output importance map, blurRadius: blur radius, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: any valid grid/block size

extern "C" __global__ void kernel_entry(float* inRadiance, float* outImportance, int blurRadius, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;

    float sumRadiance = 0.0f;
    for (int i = -blurRadius; i <= blurRadius; ++i) {
        for (int j = -blurRadius; j <= blurRadius; ++j) {
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                long long nidx = static_cast<long long>(ny) * width + nx;
                sumRadiance += inRadiance[nidx];
            }
        }
    }

    outImportance[idx] = sumRadiance / ((blurRadius * 2 + 1) * (blurRadius * 2 + 1));
}
