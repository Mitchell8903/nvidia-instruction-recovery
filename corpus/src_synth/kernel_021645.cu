// task: Select individuals from a double population using fitness proportionate selection.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* pop1, double* pop2, float* fitness1, float* fitness2, int pop_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pop_size) return;

    double sum_fit1 = 0.0, sum_fit2 = 0.0;
    for (int i = 0; i < pop_size; ++i) {
        sum_fit1 += fitness1[i];
        sum_fit2 += fitness2[i];
    }

    // Removed __syncthreads() here to introduce WAR race
    if (idx == 0) {
        double rand1 = __sinf((float)clock() / CLOCKS_PER_SEC * idx);
        double rand2 = __sinf((float)clock() / CLOCKS_PER_SEC * (idx + pop_size));
        int selected_idx1 = -1, selected_idx2 = -1;
        while (selected_idx1 == -1 || selected_idx2 == -1) {
            double rand_fit1 = rand1 * sum_fit1;
            double cum_fit1 = 0.0;
            for (int i = 0; i < pop_size; ++i) {
                cum_fit1 += fitness1[i];
                if (cum_fit1 >= rand_fit1) {
                    selected_idx1 = i;
                    break;
                }
            }

            double rand_fit2 = rand2 * sum_fit2;
            double cum_fit2 = 0.0;
            for (int i = 0; i < pop_size; ++i) {
                cum_fit2 += fitness2[i];
                if (cum_fit2 >= rand_fit2) {
                    selected_idx2 = i;
                    break;
                }
            }
        }

        // Swapped order of write and read
        pop1[idx] = pop1[selected_idx1];
        pop2[idx] = pop2[selected_idx2];
    }
}
