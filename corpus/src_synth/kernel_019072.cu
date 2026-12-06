// task: Feature map warping with current flow (bilinear, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_map: input feature map, flow_field: flow vector field,
//         out_map: output warped feature map, width: image width, height: image height
// bounds: 0 <= src_map[i][j][k] <= 255, -1 < flow_field[i][j][k] < 1, 0 <= i < width, 0 <= j < height, k = 0 (channels)
// launch: grid stride loop with dynamic shared memory

__device__ float bilinear_interp(float* src_map, int width, int height, int channel, float x, float y) {
    int ix = int(x);
    int iy = int(y);
    float fx = x - ix;
    float fy = y - iy;

    if (ix < 0 || ix >= width-1 || iy < 0 || iy >= height-1) return src_map[width*height*channel + iy*width + ix];

    float c00 = src_map[width*height*channel + iy*width + ix];
    float c10 = src_map[width*height*channel + iy*width + ix+1]; // Original: src_map[width*height*channel + iy*width + ix+1]
    float c01 = src_map[width*height*channel + (iy+1)*width + ix];
    float c11 = src_map[width*height*channel + (iy+1)*width + ix+1];

    return c00*(1-fx)*(1-fy) + c10*fx*(1-fy) + c01*(1-fx)*fy + c11*fx*fy;
}

extern "C" __global__ void kernel_entry(float* src_map, float* flow_field, float* out_map, int width, int height, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    for (int k = 0; k < channels; ++k) {
        float x = idx + flow_field[height*width*k + idy*width + idx];
        float y = idy + flow_field[height*width*k + idy*width + idx + width*height];

        out_map[height*width*k + idy*width + idx] = bilinear_interp(src_map, width, height, k, x, y);
    }
}
