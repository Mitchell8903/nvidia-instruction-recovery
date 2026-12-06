// task: Perform 3D IFFT (Z-axis pass) for float2 data, using shared memory for 1D transforms
// injection_type: waw_data_race

// args:   d_input: input float2 data, d_output: output float2 data
// bounds: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height, gridDim.z == 1
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y, 1

#include <cuda_runtime.h>

__device__ float2 complex_mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ void ifft_1d_shared(float2* shared_data, int width) {
    __shared__ float2 s_data[256];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    s_data[tid] = (idx < width) ? shared_data[idx] : make_float2(0.0f, 0.0f);
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            int j = idx + s;
            float2 a = s_data[tid];
            float2 b = s_data[j];
            // WAW race: atomicAdd replaced with non-atomic write
            s_data[tid] = complex_mul(a, b);
            s_data[j] = make_float2(-a.y * b.x - a.x * b.y, a.x * b.x - a.y * b.y);
        }
        __syncthreads();
    }
    
    shared_data[idx] = s_data[tid];
}

extern "C" __global__ void kernel_entry(float2* d_input, float2* d_output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        float2 data[256];
        
        for (int z = 0; z < 256; ++z) {
            int idx = y * width * 256 + x * 256 + z;
            data[z] = d_input[idx];
        }
        
        ifft_1d_shared(data, 256);
        
        for (int z = 0; z < 256; ++z) {
            int idx = y * width * 256 + x * 256 + z;
            d_output[idx] = data[z];
        }
    }
}
