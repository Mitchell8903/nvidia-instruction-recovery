// task: Float 3D Trilinear Interpolation
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float trilinear_interpolate(float* data, int width, int height, int depth,
                                       float x, float y, float z) {
    int x0 = (int)x;
    int y0 = (int)y;
    int z0 = (int)z;
    float xf = x - x0;
    float yf = y - y0;
    float zf = z - z0;

    float* v000 = &data[(long long)z0 * width * height + y0 * width + x0];
    float* v100 = &data[(long long)z0 * width * height + y0 * width + (x0 + 1)];
    float* v010 = &data[(long long)z0 * width * height + (y0 + 1) * width + x0];
    float* v110 = &data[(long long)z0 * width * height + (y0 + 1) * width + (x0 + 1)];
    float* v001 = &data[((long long)z0 + 1) * width * height + y0 * width + x0];
    float* v101 = &data[((long long)z0 + 1) * width * height + y0 * width + (x0 + 1)];
    float* v011 = &data[((long long)z0 + 1) * width * height + (y0 + 1) * width + x0];
    float* v111 = &data[((long long)z0 + 1) * width * height + (y0 + 1) * width + (x0 + 1)];

    float v00 = v000[0] * (1 - zf) + v001[0] * zf;
    float v10 = v100[0] * (1 - zf) + v101[0] * zf;
    float v01 = v010[0] * (1 - zf) + v011[0] * zf;
    float v11 = v110[0] * (1 - zf) + v111[0] * zf;

    float v0 = v00 * (1 - yf) + v01 * yf;
    float v1 = v10 * (1 - yf) + v11 * yf;

    return v0 * (1 - xf) + v1 * xf;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth,
                                        float x_min, float x_max, float y_min, float y_max, float z_min, float z_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * depth) return;

    int x = idx % width;
    int y = (idx / width) % height;
    int z = idx / (width * height);

    float px = x_min + (x_max - x_min) * ((float)x + 0.5f) / width;
    float py = y_min + (y_max - y_min) * ((float)y + 0.5f) / height;
    float pz = z_min + (z_max - z_min) * ((float)z + 0.5f) / depth;

    output[idx] = trilinear_interpolate(input, width, height, depth, px, py, pz);
}
