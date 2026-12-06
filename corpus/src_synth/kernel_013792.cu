// task: Image Hessian matrix calculation, float, 3D, per voxel
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data: input image data as a 3D array of floats
// bounds: in_data is at least width x height x depth
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= depth

extern "C" __global__ void kernel_entry(float* out_hessian, const float* in_data, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float h_xx, h_xy, h_xz, h_yy, h_yz, h_zz;

    // Calculate Hessian matrix elements
    if (x > 0 && x < width - 1 && y > 0 && y < height - 1 && z > 0 && z < depth - 1) {
        float fx0 = in_data[(z * height + y) * width + x - 1];
        float fx1 = in_data[(z * height + y) * width + x + 1];
        float fy0 = in_data[((z + 1) * height + y) * width + x];
        float fy1 = in_data[((z - 1) * height + y) * width + x];
        float fz0 = in_data[(z * height + (y + 1)) * width + x];
        float fz1 = in_data[(z * height + (y - 1)) * width + x];

        h_xx = (fx1 - fx0);
        h_xy = ((in_data[((z + 1) * height + y) * width + x + 1] - in_data[((z + 1) * height + y) * width + x - 1]) -
                (in_data[((z - 1) * height + y) * width + x + 1] - in_data[((z - 1) * height + y) * width + x - 1])) / 4.0f;
        h_xz = ((in_data[(z * height + (y + 1)) * width + x + 1] - in_data[(z * height + (y + 1)) * width + x - 1]) -
                (in_data[(z * height + (y - 1)) * width + x + 1] - in_data[(z * height + (y - 1)) * width + x - 1])) / 4.0f;
        h_yy = (fy1 - fy0);
        h_yz = ((in_data[((z + 1) * height + y + 1) * width + x] - in_data[((z + 1) * height + y - 1) * width + x]) -
                (in_data[((z - 1) * height + y + 1) * width + x] - in_data[((z - 1) * height + y - 1) * width + x])) / 4.0f;
        h_zz = (fz1 - fz0);
    } else {
        // Handle edge cases if necessary
        h_xx = h_xy = h_xz = h_yy = h_yz = h_zz = 0.0f;
    }

    // Store Hessian matrix in output array
    long long index = (z * height + y) * width + x;
    out_hessian[index] = h_xx;  // WAW race vulnerability
    out_hessian[index + width * height] = h_xy;
    out_hessian[index + 2 * width * height] = h_xz;
    out_hessian[index + 3 * width * height] = h_yy;
    out_hessian[index + 4 * width * height] = h_yz;
    out_hessian[index + 5 * width * height] = h_zz;
}
