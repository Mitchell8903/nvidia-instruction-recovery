// task: Convert YUV 4:4:4 to NV21 format (planar Y, interleaved VU)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* src_yuv444, char* dst_nv21, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Convert YUV 4:4:4 to NV21
    int y_index = y * width + x;
    char y_value = src_yuv444[y_index];
    dst_nv21[y_index] = y_value;

    if (x % 2 == 0 && y % 2 == 0) {
        // Removed __syncthreads() here
        int uv_index = (height / 2) * (width / 2) + (y / 2) * (width / 2) + (x / 2);
        char u_value = src_yuv444[y_index + width * height];
        char v_value = src_yuv444[y_index + width * height + 1];
        dst_nv21[width * height + uv_index] = v_value;
        dst_nv21[width * height + uv_index + 1] = u_value;
    }
}
