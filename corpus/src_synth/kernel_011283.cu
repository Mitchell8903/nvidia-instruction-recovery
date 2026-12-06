// task: Scatter float values from source to destination based on int32 index array.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   source (input), indices (input), dest (output), N (int)
// bounds: 0 <= indices[i] < gridDim.x * blockDim.x for all i in [0, N-1]
// launch: 1D block, 1D grid

__device__ __forceinline__ void atomicAdd(float* dst, int idx, float val) {
    int offset = idx * sizeof(float);
    atomicAdd((float*)((char*)dst + offset), val);
}

extern "C" __global__ void kernel_entry(const float* source, const int32_t* indices, float* dest, int N) {
    for (int i = threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        int index = indices[i];
        if (index >= 0 && index < gridDim.x * blockDim.x) {
            atomicAdd(dest, index, source[i]); // Removed __syncthreads()
        }
    }
}
