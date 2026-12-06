// task: Convert YUV to NV12 format (planar Y, interleaved UV)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_yuv: input YUV data, out_nv12: output NV12 data, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: any valid grid/block size
extern "C" __global__ void kernel_entry(char* in_yuv, char* out_nv12, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int y_idx = y * width + x;
    const char y_val = in_yuv[y_idx];

    const int uv_offset = width * height;
    const int u_idx = uv_offset + (y >> 1) * (width >> 1) + (x >> 1);
    const int v_idx = u_idx + 1;

    if ((x & 0x01) == 0 && (y & 0x01) == 0) {
        out_nv12[uv_offset + u_idx * 2] = in_yuv[u_idx];
        out_nv12[uv_offset + v_idx * 2] = in_yuv[v_idx];
    }

    out_nv12[y_idx] = y_val;
}
