// task: Normalize 3D atmospheric variable to a 0-1 range in-place (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   var : input/output 3D array of float values
// bounds: gridDim.x * blockDim.x is total number of elements in 3D array
// launch: 1D launch with grid size equal to the size of the 3D array

extern "C" __global__ void kernel_entry(float* var) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float min_val = var[0];
        float max_val = var[0];
        for (long long i = 1; i < gridDim.x * blockDim.x; ++i) {
            if (var[i] < min_val) min_val = var[i];
            if (var[i] > max_val) max_val = var[i];
        }
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        float scale = max_val - min_val;
        if (scale == 0.0f) scale = 1.0f; // Avoid division by zero
        for (long long i = idx; i < gridDim.x * blockDim.x; ++i += blockDim.x * gridDim.x) {
            var[i] = (var[i] - min_val) / scale;
        }
    }
}
