// task: Nearest neighbor 3D volume interpolation (int8)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data: input volume data in int8, dimx: width, dimy: height, dimz: depth, output: output volume, scale_factor: scaling factor for interpolation
// bounds: 0 <= x, y, z < dimx * dimy * dimz; 0 <= output_x, output_y, output_z < (dimx - 1) * (dimy - 1) * (dimz - 1)
// launch: gridDim.x = ceil((dimx - 1) / blockDim.x), gridDim.y = ceil((dimy - 1) / blockDim.y), gridDim.z = ceil((dimz - 1) / blockDim.z)

extern "C" __global__ void kernel_entry(const int8_t* src_data, const int dimx, const int dimy, const int dimz, float* output, const float scale_factor) {
    long long output_index = blockIdx.x * blockDim.x + threadIdx.x +
                             blockIdx.y * blockDim.y * gridDim.x * blockDim.x +
                             blockIdx.z * blockDim.z * gridDim.x * blockDim.y;
    if (output_index >= (dimx - 1) * (dimy - 1) * (dimz - 1)) {
        return;
    }

    long long src_x = output_index % (dimx - 1);
    long long src_y = (output_index / (dimx - 1)) % (dimy - 1);
    long long src_z = (output_index / ((dimx - 1) * (dimy - 1))) % (dimz - 1);

    float scale_x = static_cast<float>(src_x) / (dimx - 1) * scale_factor;
    float scale_y = static_cast<float>(src_y) / (dimy - 1) * scale_factor;
    float scale_z = static_cast<float>(src_z) / (dimz - 1) * scale_factor;

    long long x0 = static_cast<long long>(scale_x);
    long long y0 = static_cast<long long>(scale_y);
    long long z0 = static_cast<long long>(scale_z);

    float dx = scale_x - x0;
    float dy = scale_y - y0;
    float dz = scale_z - z0;

    int8_t v111 = src_data[x0 * dimy * dimz + y0 * dimz + z0];
    int8_t v211 = src_data[(x0 + 1) * dimy * dimz + y0 * dimz + z0];
    int8_t v121 = src_data[x0 * dimy * dimz + (y0 + 1) * dimz + z0];
    int8_t v221 = src_data[(x0 + 1) * dimy * dimz + (y0 + 1) * dimz + z0];
    int8_t v112 = src_data[x0 * dimy * dimz + y0 * dimz + (z0 + 1)];
    int8_t v212 = src_data[(x0 + 1) * dimy * dimz + y0 * dimz + (z0 + 1)];
    int8_t v122 = src_data[x0 * dimy * dimz + (y0 + 1) * dimz + (z0 + 1)];
    int8_t v222 = src_data[(x0 + 1) * dimy * dimz + (y0 + 1) * dimz + (z0 + 1)];

    output[output_index] = static_cast<float>(
        v111 * (1.0f - dx) * (1.0f - dy) * (1.0f - dz) +
        v211 * dx * (1.0f - dy) * (1.0f - dz) +
        v121 * (1.0f - dx) * dy * (1.0f - dz) +
        v221 * dx * dy * (1.0f - dz) +
        v112 * (1.0f - dx) * (1.0f - dy) * dz +
        v212 * dx * (1.0f - dy) * dz +
        v122 * (1.0f - dx) * dy * dz +
        v222 * dx * dy * dz
    );
}
