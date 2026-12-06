// task: 3D FDK backprojection, int16 output, float internal calculations, trilinear interpolation
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data (input volume data as int16), out_data (output projection data as int16), 
// bounds: volume dimensions are multiples of 8, grid and block sizes must be powers of two
// launch: gridDim.x * blockDim.x == output size along x-axis

__device__ float interpolate(float* data, int index, int w) {
    int i = index / (w * 2);
    int j = (index - i * w * 2) / 2;
    int k = index % 2;

    float t1 = __ldca(&data[(i + 0) * w * 2 + j * 2 + k]);
    float t2 = __ldca(&data[(i + 0) * w * 2 + j * 2 + (k + 1)]);
    float t3 = __ldca(&data[(i + 1) * w * 2 + j * 2 + k]);
    float t4 = __ldca(&data[(i + 1) * w * 2 + j * 2 + (k + 1)]);

    return t1;
}

extern "C" __global__ void kernel_entry(const int16_t* in_data, int16_t* out_data, float scale, int width, int height, int depth, int step) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width * step) return;

    __shared__ float shared_data[8 * 8];
    int index = x / step;
    int w = width / step;
    int h = height / step;
    int d = depth / step;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                int xi = index + i * step;
                int yi = threadIdx.y + j * 8;
                int zi = threadIdx.z + k * 8;

                if (xi >= width || yi >= height || zi >= depth) continue;

                float weight = scale * sqrtf(i * i + j * j + k * k);
                sum += interpolate(const_cast<float*>(reinterpret_cast<const float*>(in_data)), xi + yi * w + zi * w * h, w) * weight;
            }
        }
    }

    // Remove __syncthreads()
    // __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        out_data[x] = static_cast<int16_t>(sum / 27.0f);
    }
}
