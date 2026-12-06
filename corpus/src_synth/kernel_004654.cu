// task: Sort `float` array, find median, then partition around it (fused sort-partition)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input (float array to sort), n (size of the array)
// bounds: n > 0, input is not null
// launch: any grid/block size
extern "C" __global__ void kernel_entry(float* input, int n) {
    if (n <= 1) return; // trivially sorted

    // Sort
    for (int stride = 2; stride < n; stride <<= 1) {
        for (long long i = 0; i + stride < n; i += stride * 2) {
            int mid = i + stride / 2;
            if (input[mid] > input[i]) { // Remove __syncthreads() here
                float temp = input[mid];
                input[mid] = input[i];
                input[i] = temp;
            }
        }
    }

    // Find median
    float median;
    if (n % 2 == 0) {
        median = (input[n / 2 - 1] + input[n / 2]) / 2.0f;
    } else {
        median = input[n / 2];
    }

    // Partition around median
    for (long long i = 0; i < n; ++i) {
        if (input[i] > median) {
            float temp = input[i];
            input[i] = input[n - 1];
            input[n - 1] = temp;
            --i;
            --n;
        }
    }
}
