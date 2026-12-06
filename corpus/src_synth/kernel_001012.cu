// task: Upsample 3D tensor by nearest neighbor, float32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int* src_shape, int* dst_shape) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dst_shape[0] || y >= dst_shape[1] || z >= dst_shape[2]) {
        return;
    }

    const int src_x = x / (dst_shape[0] / src_shape[0]);
    const int src_y = y / (dst_shape[1] / src_shape[1]);
    const int src_z = z / (dst_shape[2] / src_shape[2]);

    const long long src_index = (src_z * src_shape[1] + src_y) * src_shape[0] + src_x;
    const long long dst_index = x + y * dst_shape[0] + z * dst_shape[0] * dst_shape[1];

    dst_data[dst_index] = src_data[src_index + 1]; // Injected oob_read vulnerability
}
