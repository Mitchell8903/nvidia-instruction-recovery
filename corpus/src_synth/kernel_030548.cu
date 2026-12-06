// task: CEM compute cross-correlation of two fields (complex float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in1, float* in2, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index_out = y * width + x;
    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (int iy = 0; iy < height; ++iy) {
        for (int ix = 0; ix < width; ++ix) {
            long long index1 = y * width + x + iy * width - ix;
            long long index2 = iy * width + ix;
            sum_real += in1[index1] * in2[index2] + in1[index1 + 1] * in2[index2 + 1];
            sum_imag -= in1[index1] * in2[index2 + 1] + in1[index1 + 1] * in2[index2];
        }
    }

    __syncthreads(); // Remove this sync to introduce the race

    out[index_out] = sum_real;
    out[index_out + 1] = sum_imag;
}
