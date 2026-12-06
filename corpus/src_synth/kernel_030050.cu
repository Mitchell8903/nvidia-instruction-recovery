// task: Remove duplicate illegal edges from a work queue before processing (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* work_queue, int* queue_size, float epsilon
// bounds: None
// launch: Grid-stride loop with each thread checking one edge

extern "C" __global__ void kernel_entry(float* work_queue, int* queue_size, float epsilon) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    // Initialize local copy of queue size
    int qsize = *queue_size;

    for (int i = tid; i < qsize - 1; i += stride) {
        float* edge_i = work_queue + i * 2;
        float* edge_j = work_queue + (i + 1) * 2;

        __syncthreads(); // Removed to introduce race

        if (abs(edge_i[0] - edge_j[0]) < epsilon && abs(edge_i[1] - edge_j[1]) < epsilon) {
            // Duplicate found, shift elements
            for (int j = i + 1; j < qsize - 1; ++j) {
                work_queue[j * 2] = work_queue[(j + 1) * 2];
                work_queue[j * 2 + 1] = work_queue[(j + 1) * 2 + 1];
            }

            // Update queue size
            __syncthreads(); // Removed to introduce race
            atomicSub(queue_size, 1);
            break;
        }
    }
}
