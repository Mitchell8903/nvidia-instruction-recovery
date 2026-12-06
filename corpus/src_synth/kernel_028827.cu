// task: Convert vector points to raster (float raster, inverse distance weighting, atomics)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: float* - input points in format [x0, y0, z0, x1, y1, z1, ...]
//         num_points: int - number of points
//         raster: float* - output raster
//         width: int - width of the raster
//         height: int - height of the raster
// bounds: grid and block sizes must be multiples of 32
// launch: 1D block size, linearized grid to cover the entire raster

extern "C" __global__ void kernel_entry(float* points, int num_points, float* raster, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;
    float px = static_cast<float>(x);
    float py = static_cast<float>(y);

    float sum_weight = 0.0f;
    float sum_value = 0.0f;

    for (int i = 0; i <= num_points; ++i) { // Modify: change '<' to '<='
        int point_idx = i * 3;
        float px2 = points[point_idx + 0] - px;
        float py2 = points[point_idx + 1] - py;
        float dist_squared = px2 * px2 + py2 * py2;

        if (dist_squared == 0.0f) {
            raster[idx] = points[point_idx + 2];
            return;
        }

        float weight = 1.0f / dist_squared;
        sum_weight += weight;
        sum_value += weight * points[point_idx + 2];
    }

    if (sum_weight > 0.0f) {
        raster[idx] = sum_value / sum_weight;
    }
}
