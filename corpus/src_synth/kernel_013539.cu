// task: Fan-beam FBP backprojection, double, linear interpolation, in-place
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_out[double*]    - Output image data
// bounds: d_out is a 2D array with dimensions [image_height][image_width]
// launch: grid-stride loop, no shared memory

__device__ double interpolate(double v1, double v2, float t) {
    return (1.0f - t) * v1 + t * v2;
}

extern "C" __global__ void kernel_entry(double* d_out, const double* d_proj, int proj_height, int proj_width, int image_height, int image_width, float scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= image_width || y >= image_height) {
        return;
    }

    double sum = 0.0;
    int count = 0;

    for (int proj_y = 0; proj_y < proj_height; ++proj_y) {
        float angle = (float)proj_y * scale_factor;
        const double* proj_row = d_proj + proj_y * proj_width;

        // Linear interpolation
        int ix1 = (int)(x / scale_factor);
        int ix2 = ix1 + 1;
        if (ix1 < 0 || ix1 >= proj_width - 1 || ix2 < 0 || ix2 >= proj_width - 1) {
            continue;
        }

        double v1 = proj_row[ix1];
        double v2 = proj_row[ix2];
        float t = x / scale_factor - ix1;
        double val = interpolate(v1, v2, t);

        sum += val; // WAW data race: multiple threads can write to the same location
        ++count;   // WAW data race: multiple threads can write to the same location
    }

    if (count > 0) {
        d_out[y * image_width + x] = sum / count;
    }
}
