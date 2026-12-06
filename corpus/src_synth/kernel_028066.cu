// task: Mid-Side encoder (float, M=(L+R)/2, S=(L-R)/2, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   L (input left channel), R (input right channel)
// bounds: L and R are non-null float pointers of equal length
// launch: Grid size is 1, block size matches array size

__device__ __forceinline__
float processSample(float l, float r) {
    return 0.5f * (l + r);
}

extern "C" __global__ void kernel_entry(float* L, float* R, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float mid = processSample(L[idx], R[idx]);
        L[idx] = mid;  // Removed the barrier to create WAR
        R[idx] = 0.5f * (L[idx] - R[idx]);
    }
}
