// task: Compute mean of a 2D seismic slice, single precision, shared memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   data (float pointer to input data), width (int, grid width), height (int, grid height)
// bounds: data is at least width*height elements, width and height are positive
// launch: 1D block of size width, height grid

__device__ float avg_shared(float local_data[], int idx) {
    return __fdiv_rn(__shfl_xor_sync(0xFFFFFFFF, local_data[idx], 1), 2);
}

extern "C" __global__ void kernel_entry(float *data, float *result, int width, int height) {
    extern __shared__ float shared[];
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long linear_idx = (long long)idy * width + idx;

    if (idx < width && idy < height) {
        shared[threadIdx.y * blockDim.x + threadIdx.x] = data[linear_idx];
        __syncthreads();
        
        int x = 0, y = 0;
        while (x < blockDim.x || y < blockDim.y) {
            shared[threadIdx.y * blockDim.x + threadIdx.x] += avg_shared(shared, idx + x);
            shared[threadIdx.y * blockDim.x + threadIdx.x] += avg_shared(shared, idy * width + idx + y);
            x++;
            y++;
        }
        
        if (idx == 0 && idy == 0) {
            result[blockIdx.y] = __fdiv_rn(shared[0], width * height);
        }
    }
}
