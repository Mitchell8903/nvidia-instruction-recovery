// task: Compute 3D spatial derivative of a seismic volume (Dx, Dy, Dz), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float central_diff_1d(float* data, long long idx, int size) {
    if (idx > 0 && idx < size - 1) {
        return (data[idx + 1] - data[idx - 1]) / 2.0f;
    } else if (idx == 0) {
        return (data[1] - data[0]);
    } else {
        return (data[size - 1] - data[size - 2]);
    }
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_dx, float* out_dy, float* out_dz,
                                       int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx < width && idy < height && idz < depth) {
        out_dx[idx + idy * width + idz * width * height] = central_diff_1d(in_data, idx + idy * width + idz * width * height, width);
        __syncthreads(); // Removed
        out_dy[idx + idy * width + idz * width * height] = central_diff_1d(&in_data[width], idx + idy * width + idz * width * height, height);
        out_dz[idx + idy * width + idz * width * height] = central_diff_1d(&in_data[width * height], idx + idy * width + idz * width * height, depth);
    }
}
