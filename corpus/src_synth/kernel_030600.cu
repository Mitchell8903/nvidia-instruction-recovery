// task: CEM apply a high-pass filter to field data (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   field_data - input float field data, output filtered data
// bounds: assumes field_data is a 2D array with dimensions width x height
// launch: grid-stride loop over the entire 2D field, requires at least one block per row

__device__ float high_pass_filter(float center, float north, float south, float east, float west) {
    return center - (north + south + east + west) * 0.25f;
}

extern "C" __global__ void kernel_entry(float* field_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float center = field_data[y * width + x];
        float north  = y > 0 ? field_data[(y - 1) * width + x] : center;
        float south  = y < height - 1 ? field_data[(y + 1) * width + x] : center;
        float east   = x < width - 1 ? field_data[y * width + (x + 1)] : center;
        float west   = x > 0 ? field_data[y * width + (x - 1)] : center;

        // Inject WAW data race
        field_data[y * width + x] = high_pass_filter(center, north, south, east, west);
    }
}
