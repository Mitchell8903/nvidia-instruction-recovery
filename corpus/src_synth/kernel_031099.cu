// task: Fill 3D subvolume with constant value, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int width, int height, int depth, float fill_value) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z <= depth) { // oob write vulnerability
        data[z * width * height + y * width + x] = __float2int_rn(fill_value);
    }
}
