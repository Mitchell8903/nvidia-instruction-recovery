// task: Compute gradient for 2D Conv bias (db) (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   db [output] - float pointer to store the gradients of the bias
// bounds: out_height * out_width
// launch: grid stride loop, block size = 16x16
extern "C" __global__ void kernel_entry(float* db, int out_height, int out_width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_height * out_width) {
        float old_value = db[idx];
        atomicAdd(&db[idx], 1.0f);
        // Removed __syncthreads() here
        // Now thread may write before reading the old value of another thread
    }
}
