// task: Graph partitioning by label propagation (int partition IDs)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int* labels - input partition IDs, size [N]
// bounds: N > 0, grid size multiple of block size
// launch: None

extern "C" __global__ void kernel_entry(int* labels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    if (idx < N) {
        int min_label = INT_MAX;
        int count = 0;

        for (long long i = idx; i >= 0; i -= N) {
            if (labels[i] != -1 && labels[i] < min_label) {
                min_label = labels[i];
                count = 1;
            } else if (labels[i] == min_label) {
                ++count;
            }
        }

        for (long long i = idx + N; i < N; i += N) {
            if (labels[i] != -1 && labels[i] < min_label) {
                min_label = labels[i];
                count = 1;
            } else if (labels[i] == min_label) {
                ++count;
            }
        }

        // WAW data race vulnerability
        labels[idx] = idx % 2 ? -1 : min_label;  // Remove the guard and write conditionally
    }
}
