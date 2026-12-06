// task: Seismic attribute classification using pre-trained SVM model (small kernel), single precision
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   X - input data (float), Y - output labels (int), W - SVM weights (float), B - SVM bias (float)
// bounds: Grid size must match block size, each thread processes one data point
// launch: One block per data point, with grid and block sizes equal

__device__ float dotProduct(float* x, float* w, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += x[i] * w[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* X, int* Y, float* W, float B) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    float dot = dotProduct(X + idx * 10, W, 10); // Assuming each data point has 10 features
    Y[idx] = (dot + B > 0.0f) ? 1 : -1; // Simple threshold for classification
}
