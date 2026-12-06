// task: Update pheromone matrix with atomicAdd using __int_as_float for half-precision.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float h2f(unsigned short half) {
    return __int_as_float(*reinterpret_cast<int*>(&half));
}

__device__ unsigned short f2h(float f) {
    int i = __float_as_int(f);
    return *reinterpret_cast<unsigned short*>(&i);
}

extern "C" __global__ void kernel_entry(
    float* pheromone_matrix, 
    const char* updates, 
    long long width, 
    long long height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        float update_value = h2f(updates[idx + 1]); // Shift read index by +1
        atomicAdd(&pheromone_matrix[idx], update_value);
    }
}
