// task: Apply colormap to a 3D scalar field (float to float4)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dataIn - input 3D scalar field, size = width * height * depth
// bounds: width > 0, height > 0, depth > 0, dataIn is not null
// launch: grid stride loop with dynamic shared memory

__device__ float4 colormap(float value) {
    const float4 colors[256] = {
        /* Define your colormap here */
    };
    int index = __float2int_rz(value * 255.0f);
    if (index < 0) index = 0;
    else if (index >= 256) index = 255;
    return colors[index];
}

extern "C" __global__ void kernel_entry(float* dataIn, float4* dataOut, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long index = z * (long long)width * height + y * (long long)width + x;
    dataOut[index] = colormap(dataIn[index]);
}
