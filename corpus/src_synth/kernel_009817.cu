// task: Compute peptide retention time prediction using deep learning features (float, batched inference)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   features - [batch_size, feature_count] input features
// bounds: 0 <= batch_size <= 1024
//         0 <= feature_count <= 512
// launch: grid-stride loop over batch_size with block_size = (32, 32)
extern "C" __global__ void kernel_entry(float* features) {
    const int batch_size = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_size >= 1024) return;

    const int feature_count = blockIdx.y * blockDim.y + threadIdx.y;
    if (feature_count >= 512) return;

    // Example operation: compute a simple activation function
    float result = features[batch_size * 512 + feature_count + 1];  // Out-of-bounds read
    result = fmaxf(result, 0.0f);
    result = tanhf(result);

    // Store the result back (hypothetical output array)
    // Assuming an output array is passed and handled externally
}
