// task: Chroma subsampling 4:4:4 to 4:2:0 (YUV, float, averaging)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void chroma_subsample(float* __restrict__ yuv_in, float* __restrict__ yuv_out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Calculate the indices for the 4:2:0 output
    const int out_x = x / 2;
    const int out_y = y / 2;

    // Read the Y component
    const float y_val = yuv_in[y * width + x];

    // Initialize U and V with a default value (e.g., 0)
    float u_sum = 0.0f, v_sum = 0.0f;
    int count = 0;

    // Loop over the 4x4 block to average the chroma values
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx >= width || ny >= height) continue;

            u_sum += yuv_in[ny * width + nx];
            v_sum += yuv_in[(ny + height) * width + nx]; // Out-of-bounds write here
            ++count;
        }
    }

    // Average the U and V values
    const float u_avg = u_sum / count;
    const float v_avg = v_sum / count;

    // Write the output
    if (out_x >= 0 && out_y >= 0) {
        yuv_out[out_y * (width / 2) + out_x] = y_val;
        yuv_out[(out_y * (width / 2) + out_x) + (height / 4)] = u_avg;
        yuv_out[(out_y * (width / 2) + out_x) + (height / 4) * 2] = v_avg;
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ yuv_in, float* __restrict__ yuv_out, int width, int height) {
    chroma_subsample(yuv_in, yuv_out, width, height);
}
