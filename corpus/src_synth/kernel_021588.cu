// task: Evaluate float fitness using a composite benchmark function like Schwefel's function
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats, n - number of elements in x
// bounds: x is assumed to be within [-500.0, 500.0]
// launch: grid stride loop with block size of (1, 1)
extern "C" __global__ void kernel_entry(float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float xi = x[i];
        sum += xi * xi - 10.0f * cos(2.0f * M_PI * xi);
    }
    
    __syncthreads(); // Remove this
    x[idx] = sum;
}
