// task: Compute fused (Ix_sq, Iy_sq, IxIy) (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   Ix: input image gradient x (int)
//         Iy: input image gradient y (int)
//         n:  number of pixels (long long)
// bounds: Ix and Iy are valid pointers to n elements each
// launch: grid-stride loop, full extent of bounds

__device__ void compute_squares_and_product(int x, int y, float* Ix_sq, float* Iy_sq, float* IxIy) {
    *Ix_sq = static_cast<float>(x) * x; // Removed atomicAdd
    *Iy_sq = static_cast<float>(y) * y; // Removed atomicExch
    *IxIy = static_cast<float>(x) * y;  // Removed atomicCAS
}

extern "C" __global__ void kernel_entry(const int* Ix, const int* Iy, float* Ix_sq, float* Iy_sq, float* IxIy, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        compute_squares_and_product(Ix[idx], Iy[idx], &Ix_sq[idx], &Iy_sq[idx], &IxIy[idx]);
    }
}
