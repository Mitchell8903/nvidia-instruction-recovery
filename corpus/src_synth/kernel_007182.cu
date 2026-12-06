// task: Prolongate 3D correction to fine grid (multigrid V-cycle, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input data, shape[0]: width, shape[1]: height, shape[2]: depth, dst: output data, correction: correction values, stride: correction stride
// bounds: src and dst must have at least (shape[0]+2)*(shape[1]+2)*(shape[2]+2) elements. correction has shape[0]*shape[1]*shape[2] elements.
// launch: gridDim.x * blockDim.x >= shape[0], gridDim.y * blockDim.y >= shape[1], gridDim.z * blockDim.z >= shape[2]

__device__ float prolongate_correction(int x, int y, int z, const float* correction, int stride) {
    int idx = x + y * stride + z * stride * stride;
    return correction[idx];
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, const float* correction, int* shape, int* stride) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= shape[0] || y >= shape[1] || z >= shape[2]) return;

    long long idx = x + y * stride[0] + z * stride[0] * stride[1];
    dst[idx] = src[idx] + prolongate_correction(x, y, z, correction, stride[2]);
}
