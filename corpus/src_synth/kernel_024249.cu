// task: Trilinear 3D volume interpolation with clamp-to-edge border (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input 3D volume data of size width * height * depth, in row-major order
//        out: output interpolated values, same dimensions as data
//        width, height, depth: dimensions of the input volume
//        x, y, z: grid coordinates to interpolate
// bounds: width, height, depth must be powers of 2 and at least 4
// launch: (width+7)/8 * (height+7)/8 * (depth+7)/8 threads per block, at least one block per dimension

__device__ float trilinearInterpolate(const float* data, int width, int height, int depth, float x, float y, float z) {
    // Clamp to edge
    int xi = __float2int_rz(fminf(fmaxf(x, 0.0f), width - 1.0f));
    int yi = __float2int_rz(fminf(fmaxf(y, 0.0f), height - 1.0f));
    int zi = __float2int_rz(fminf(fmaxf(z, 0.0f), depth - 1.0f));

    // Calculate fractional parts
    float dx = x - xi;
    float dy = y - yi;
    float dz = z - zi;

    // Get surrounding points
    int idx[8] = {
        zi * width * height + yi * width + xi,
        zi * width * height + yi * width + (xi + 1),
        zi * width * height + (yi + 1) * width + xi,
        zi * width * height + (yi + 1) * width + (xi + 1),
        (zi + 1) * width * height + yi * width + xi,
        (zi + 1) * width * height + yi * width + (xi + 1),
        (zi + 1) * width * height + (yi + 1) * width + xi,
        (zi + 1) * width * height + (yi + 1) * width + (xi + 1)
    };

    // Interpolate
    float c0 = data[idx[0]] * (1.0f - dx) + data[idx[1]] * dx;
    float c1 = data[idx[2]] * (1.0f - dx) + data[idx[3]] * dx;
    float c2 = data[idx[4]] * (1.0f - dx) + data[idx[5]] * dx;
    float c3 = data[idx[6]] * (1.0f - dx) + data[idx[7]] * dx;

    float b0 = c0 * (1.0f - dy) + c1 * dy;
    float b1 = c2 * (1.0f - dy) + c3 * dy;

    return b0 * (1.0f - dz) + b1 * dz;
}

extern "C" __global__ void kernel_entry(const float* data, float* out, int width, int height, int depth, const float* x_vals, const float* y_vals, const float* z_vals, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        out[idx] = trilinearInterpolate(data, width, height, depth, x_vals[idx], y_vals[idx], z_vals[idx]);
    }
    __syncthreads();  // Introduce barrier divergence by making it conditional on threadIdx.x
}
