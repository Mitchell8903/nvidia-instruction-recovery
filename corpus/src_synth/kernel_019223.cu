// task: Box filter aggregation (float cost volume, 3x3 window)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputVolume: float* - input cost volume with dimensions width x height x depth
// bounds: width >= 1, height >= 1, depth >= 1
// launch: (width+2)/32 * (height+2)/32 * ceil(depth/4.0f)
extern "C" __global__ void kernel_entry(float* inputVolume, float* outputVolume, int width, int height, int depth) {
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    int z = blockIdx.z * 4 + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int ix = x + i;
                int iy = y + j;
                int iz = z + k;

                if (ix >= 0 && ix < width && iy >= 0 && iy < height && iz >= 0 && iz < depth) {
                    sum += inputVolume[ix * height * depth + iy * depth + iz];
                }
            }
        }
    }

    outputVolume[x * height * depth + y * depth + z] = sum;
}
