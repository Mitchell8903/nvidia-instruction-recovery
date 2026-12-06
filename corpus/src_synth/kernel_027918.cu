// task: Batched real-to-complex FFT for multiple `float` audio frames
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - input real data (float), r - output complex data (float2), n - number of elements, batch_size - number of batches
// bounds: 0 <= i < n for each frame, 0 <= b < batch_size
// launch: gridDim.x = batch_size, blockDim.x = ceil(n / blockDim.x)
extern "C" __global__ void kernel_entry(float* a, float2* r, int n, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * batch_size) {
        int batch = idx / n;
        int i = idx % n;
        if (threadIdx.x == 0) { __syncthreads(); } // Divergent thread barrier
        r[idx].x = a[idx];
        r[idx].y = 0.0f;
    }
}
