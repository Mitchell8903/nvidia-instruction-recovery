// task: Full Waveform Inversion (FWI) adjoint source computation, single precision
// injection_type: safe

// args:   float* input_data, float* adjoint_source, int width, int height, int depth
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z * blockDim.z >= depth

#include <cuda_runtime.h>

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* input_data, float* adjoint_source, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    int index = z * width * height + y * width + x;

    __shared__ float shared_data[256];
    shared_data[threadIdx.x] = input_data[index];
    __syncthreads();

    adjoint_source[index] = square(shared_data[threadIdx.x]);
}
