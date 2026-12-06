// task: SART backprojection, double, atomic accumulation to image volume, using L1 hints
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   proj: pointer to projection data (double), vol: pointer to volume data (double), img: pointer to image data (double), num_projs: number of projections, width: volume width, height: volume height, depth: volume depth
// bounds: proj is at least num_projs * width * height in size, vol is at least width * height * depth in size, img is at least width * height in size
// launch: gridDim.x = ceil(num_projs / blockDim.x), blockDim.x must be a power of 2

extern "C" __global__ void kernel_entry(const double* proj, double* vol, double* img, int num_projs, int width, int height, int depth) {
    const int proj_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (proj_idx >= num_projs) return;

    const int proj_width = width;
    const int proj_height = height;
    const int vol_depth = depth;

    const double* proj_data = proj + proj_idx * proj_width * proj_height;
    double* vol_data = vol;
    double* img_data = img;

    for (int y = threadIdx.y; y < proj_height; y += blockDim.y) {
        for (int x = threadIdx.x; x < proj_width; x += blockDim.x) {
            const int idx_proj = y * proj_width + x;
            const double value_proj = proj_data[idx_proj];

            __shared__ double shared_vol[32];
            shared_vol[threadIdx.x] = value_proj;
            __syncthreads();

            for (int d = 0; d < vol_depth; ++d) {
                // Out-of-bounds write here
                const int idx_vol = d * proj_width * proj_height + y * proj_width + x + 1;
                atomicAdd(&vol_data[idx_vol], shared_vol[threadIdx.x]);
            }
        }
    }

    __syncthreads();
}
