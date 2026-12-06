// task: Optimize batch sizing (int, EOQ for production runs, vectorized).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   batch_size - number of items in a batch
// bounds: batch_size > 0
// launch: minGridDim = ceil(batch_size / blockDim.x), maxGridDim = gridDim.y, maxBlockDim = blockDim.x

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(int* batch, int batch_size, float* distances) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float min_dist = __FLT_MAX__;
        for (int i = 0; i < batch_size; ++i) {
            if (i != idx) {
                min_dist = fminf(min_dist, distance(batch[idx], batch[idx + 1], batch[i], batch[i + 1]));
            }
        }
        distances[idx] = min_dist;
    }
}
