// task: Simulate electromagnetic shower development in a calorimeter (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_showerData: pointer to float array containing shower data
// bounds: gridDim.x * blockDim.x = number of events, 1 <= blockDim.y <= 4 (layers per event)
// launch: at least one block, each block processes one event

extern "C" __global__ void kernel_entry(float* d_showerData) {
    int eventId = blockIdx.x * blockDim.x + threadIdx.x;
    if (eventId >= gridDim.x * blockDim.x) return;

    // Example operation: scale shower data
    for (int layerId = 0; layerId < blockDim.y; ++layerId) {
        float* eventData = d_showerData + eventId * blockDim.y + layerId;
        __syncthreads();

        if (threadIdx.y == layerId) {
            // Example operation: scale each element by a factor
            for (int i = 0; i < 10; ++i) {
                eventData[i] *= 2.0f;
            }
        }

        // Introduce barrier divergence
        if (blockDim.y > 2 && threadIdx.y == 0) {
            __syncthreads();
        }

        __syncthreads();
    }
}
