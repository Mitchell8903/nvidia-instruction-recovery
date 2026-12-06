// task: Update dynamic volumetric fog properties (float, time-based)
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridDim.x - number of volumes to update, blockDim.x - threads per volume
// bounds: gridDim.x * blockDim.x must not exceed the total number of volumes
// launch: at least one thread per volume

__device__ float calculateFogOpacity(float time, float duration) {
    return 1.0f - exp(-time / duration);
}

extern "C" __global__ void kernel_entry(int* volumes, int volumeCount, float currentTime, float fogDuration) {
    const long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex >= volumeCount) return;

    // Bounds check for shared memory access
    extern __shared__ float sharedVolumeOpacity[];
    sharedVolumeOpacity[threadIdx.x] = calculateFogOpacity(currentTime, fogDuration);
    __syncthreads();

    volumes[globalIndex] = static_cast<int>(sharedVolumeOpacity[threadIdx.x]);
}
