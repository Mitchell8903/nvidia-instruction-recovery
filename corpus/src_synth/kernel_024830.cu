// task: Perform robust scaling (median and IQR) for float features.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input feature vector, n_features - number of features, n_samples - number of samples
// bounds: n_features > 0, n_samples > 0
// launch: grid-stride loop over samples

__device__ float median(float* arr, int size) {
    if (size == 1) return arr[0];
    
    for (int i = 0; i < size / 2; ++i) {
        for (int j = 0; j < size - i - 1; ++j) {
            if (arr[j] > arr[j + 1]) {
                float temp = arr[j];
                arr[j] = arr[j + 1];
                arr[j + 1] = temp;
            }
        }
    }
    
    return size % 2 == 0 ? (arr[size / 2 - 1] + arr[size / 2]) / 2.0f : arr[size / 2];
}

__device__ float iqr(float* arr, int size) {
    if (size <= 2) return 0.0f;
    
    for (int i = 0; i < size / 2; ++i) {
        for (int j = 0; j < size - i - 1; ++j) {
            if (arr[j] > arr[j + 1]) {
                float temp = arr[j];
                arr[j] = arr[j + 1];
                arr[j + 1] = temp;
            }
        }
    }
    
    int q1_index = size / 4;
    int q3_index = (size * 3) / 4;
    float Q1 = arr[q1_index];
    float Q3 = arr[q3_index];
    
    return Q3 - Q1;
}

extern "C" __global__ void kernel_entry(float* data, float* scaled_data, int n_features, int n_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples * n_features) return;

    int feature = idx % n_features;
    int sample = idx / n_features;

    // Extract the column
    float* col = &data[sample * n_features];
    __shared__ float shared_col[256];

    int tid = threadIdx.x;
    if (tid < n_samples) {
        shared_col[tid] = col[feature];
    }
    // Removed __syncthreads()

    // Compute median and IQR
    float med;
    float iqr_val;

    if (n_samples <= 256) {
        med = median(shared_col, n_samples);
        iqr_val = iqr(shared_col, n_samples);
    } else {
        // Handle larger columns if needed
        // This is a placeholder for distributed median and IQR computation
        med = 0.0f; // Dummy value
        iqr_val = 0.0f; // Dummy value
    }

    // Apply scaling
    scaled_data[idx] = (col[feature] - med) / iqr_val;
}
