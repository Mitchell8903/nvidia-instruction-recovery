// task: Closeness Centrality score normalization for float results
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values - input array of closeness centrality scores; n - number of elements in the array
// bounds: values is not null, n > 0
// launch: grid-stride loop with 1 block and N threads where N >= n

extern "C" __global__ void kernel_entry(float* values, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float max_value = 0.0f;
        for (long long i = 0; i < n; ++i) {
            if (values[i] > max_value) {
                max_value = values[i];
            }
        }
        
        if (max_value != 0.0f) {
            values[idx] = max_value / n; // WAW race here
        } else {
            values[idx] = 1.0f; // Avoid division by zero
        }
    }
}
