// task: Select int individuals for breeding using a custom fitness scaling.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pop_size: population size (int), fitnesses: array of fitness scores (float*), selected: output array of selected indices (int*), scale_factor: scaling factor for fitness scores (float)
// bounds: pop_size > 0, fitnesses points to valid memory of at least pop_size floats, selected points to valid memory of at least pop_size ints
// launch: 1 block with pop_size threads

extern "C" __global__ void kernel_entry(int pop_size, float* fitnesses, int* selected, float scale_factor) {
    const int idx = threadIdx.x;

    if (idx < pop_size) {
        // Scale the fitness score
        float scaled_fitness = fitnesses[idx] * scale_factor;

        // Find the position to insert based on scaled fitness (binary search)
        int left = 0;
        int right = pop_size - 1;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (scaled_fitness > selected[mid]) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        // Shift elements to make space
        for (int i = pop_size - 1; i > left; --i) {
            selected[i] = selected[i - 1];
        }

        // Insert the current index at the correct position
        selected[left] = idx;
    }
}
