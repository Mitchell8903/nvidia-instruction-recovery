// task: Update global best tour data structure, including path and length (int, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   new_path: char*, new_length: float, current_best_path: char*, current_best_length: float*
// bounds: new_path is at most 100 characters long, new_length and current_best_length are valid floats
// launch: grid stride loop with each thread processing a single tour

__device__ void updateBestTour(char* new_path, float new_length, char* current_best_path, float* current_best_length) {
    if (new_length < *current_best_length) {
        for (int i = 0; i <= 100; ++i) { // Out-of-bounds read
            current_best_path[i] = new_path[i];
        }
        *current_best_length = new_length;
    }
}

extern "C" __global__ void kernel_entry(char* new_path, float new_length, char* current_best_path, float* current_best_length) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_index < 1000) { // Assuming at most 1000 tours
        updateBestTour(&new_path[global_index * 100], new_length, current_best_path, current_best_length);
    }
}
