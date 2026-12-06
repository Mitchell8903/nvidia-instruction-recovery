// task: Trilinear 3D interpolation on a non-uniform grid (float, pre-computed mapping)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *result, const float *data,
                                        int data_dim1, int data_dim2, int data_dim3,
                                        const float *mapping,
                                        int map_dim0, int map_dim1, int map_dim2,
                                        float x, float y, float z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_dim1 * data_dim2 * data_dim3) return;

    // Map coordinates to grid
    float f_x = mapping[idx * 3];
    float f_y = mapping[idx * 3 + 1];
    float f_z = mapping[idx * 3 + 2];

    int i_x = static_cast<int>(f_x);
    int i_y = static_cast<int>(f_y);
    int i_z = static_cast<int>(f_z);

    // Check bounds
    if (i_x < 0 || i_x >= data_dim1 - 1 ||
        i_y < 0 || i_y >= data_dim2 - 1 ||
        i_z < 0 || i_z >= data_dim3 - 1) {
        return;
    }

    float tx = f_x - i_x;
    float ty = f_y - i_y;
    float tz = f_z - i_z;

    // Interpolate
    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < 2; ++k) {
            for (int l = 0; l < 2; ++l) {
                float w = (1 - tx + j * tx) * (1 - ty + k * ty) * (1 - tz + l * tz);
                long long pos = ((i_x + j) * data_dim2 + i_y + k) * data_dim3 + i_z + l;
                result[idx] += w * data[pos];
            }
        }
    }
}
