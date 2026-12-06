// task: 3D Inverse FFT on image volume (float, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input/output 3D float array of size width*height*depth
// bounds: width, height, depth are positive integers
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height, gridDim.z * blockDim.z == depth

__device__ void ifft1d(float *data, int N) {
    __shared__ float sdata[512];
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < N) sdata[i] = data[i];
    __syncthreads();

    for (int stride = 1; stride < N; stride *= 2) {
        int k = i ^ (stride << 1);
        if ((k & stride) == 0) {
            float t = sdata[k + stride];
            sdata[k + stride] = sdata[k] - t;
            sdata[k] += t;
        }
        __syncthreads();
    }

    for (int stride = N >> 1; stride > 0; stride >>= 1) {
        int k = i ^ (stride << 1);
        if ((k & stride) == 0) {
            float t = sdata[k + stride];
            sdata[k + stride] = sdata[k] * t;
            sdata[k] *= -t;
        }
        __syncthreads();
    }

    data[i] = sdata[i];
}

extern "C" __global__ void kernel_entry(float *data, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long index = ((long long)x * height + y) * depth + z;
    float *slice = data + index;
    ifft1d(slice, width);
}
