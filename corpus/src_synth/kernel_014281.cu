// task: 3D forward Haar DWT with shared memory for slice processing (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input/output data, size: dimensions of the dataset, stride: strides between slices and elements within slices
// bounds: size[0] >= 16, size[1] % 2 == 0, size[2] % 2 == 0
// launch: gridDim.x * blockDim.x should be at least size[2]/2, gridDim.y * blockDim.y should be at least size[1], blockDim.z = 16

__device__ void haardwt_slice(float* data, int size[3], int stride[3]) {
    __shared__ float shared[16];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = threadIdx.z;
    
    if (x < size[0] && y < size[1] && z < 8) {
        int idx = (y * stride[2]) + (z * 2);
        shared[z] = data[idx];
        __syncthreads();
        
        if (z == 0) {
            float a = shared[0];
            float b = shared[1];
            shared[0] = (a + b) / 2.0f;
            shared[1] = (a - b) / 2.0f;
        }
        __syncthreads();
        
        if (z == 1) {
            float a = shared[2];
            float b = shared[3];
            shared[2] = (a + b) / 2.0f;
            shared[3] = (a - b) / 2.0f;
        }
        __syncthreads();
        
        if (z == 0 || z == 1) {
            int out_idx = (y * stride[2]) + (z * 2);
            data[out_idx] = shared[z];  // OOB write: change to data[out_idx + 1]
        }
    }
}

extern "C" __global__ void kernel_entry(float* data, int size[3], int stride[3]) {
    haardwt_slice(data, size, stride);
}
