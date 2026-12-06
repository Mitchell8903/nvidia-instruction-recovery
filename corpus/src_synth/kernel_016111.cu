// task: In-place normalize 2D wind vectors (float2).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to the 2D array of float2 wind vectors
// bounds: data points must be in [0, gridDim.x * blockDim.x) x [0, gridDim.y * blockDim.y)
// launch: (gridDim.x * blockDim.x * gridDim.y * blockDim.y) elements in data

__device__ float2 normalize(float2 vector) {
    float length = sqrtf(vector.x * vector.x + vector.y * vector.y);
    if (length == 0.0f) return make_float2(0.0f, 0.0f);
    return make_float2(vector.x / length, vector.y / length);
}

extern "C" __global__ void kernel_entry(float2* data) {
    long long idx = blockIdx.x * blockDim.x * gridDim.y * blockDim.y + 
                    threadIdx.y * blockDim.x * gridDim.y + 
                    threadIdx.z * blockDim.x + 
                    threadIdx.x;
    
    if (idx <= gridDim.x * blockDim.x * gridDim.y * blockDim.y) { // Injected out-of-bounds write
        data[idx] = normalize(data[idx]);
    }
}
