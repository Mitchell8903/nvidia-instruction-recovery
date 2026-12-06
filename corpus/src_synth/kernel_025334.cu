// task: Aggregate weighted K-NN class votes (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* votes - input array of votes, each element is a class label (int) with weight (float)
// bounds: votes array size is gridDim.x * blockDim.x
// launch: 1D launch, 1 thread per vote

extern "C" __global__ void kernel_entry(float* votes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float max_weight = -1.0f;
    int best_class = -1;

    for (int k = 0; k < 5; ++k) { // Assuming fixed K=5
        float weight = votes[idx * 2 + 1];
        if (weight > max_weight) {
            max_weight = weight;
            best_class = static_cast<int>(votes[idx * 2]);
        }
    }

    __syncthreads();

    int grid_size = gridDim.x * blockDim.x / 32; // Assuming block size is 32
    for (int step = 16; step > 0; step /= 2) {
        if (idx < step && idx + step < grid_size) {
            if (votes[(idx + step) * 2] > votes[idx * 2]) { // Out-of-bounds read here
                votes[idx * 2] = votes[(idx + step) * 2];
                votes[idx * 2 + 1] = votes[(idx + step) * 2 + 1];
            }
        }
        __syncthreads();
    }

    if (idx == 0) {
        // Write the result back to global memory
        int* class_counts = reinterpret_cast<int*>(votes);
        atomicAdd(&class_counts[best_class], 1);
    }
}
