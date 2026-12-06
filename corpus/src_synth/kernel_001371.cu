// task: Compute average pooling over time dimension for RNN output (float32).
// injection_type: oob_read

// args:   input: Input tensor of shape [batch, time, features], output: Output tensor of shape [batch, pooled_time, features]
// bounds: batch > 0, time >= pooled_time, features > 0
// launch: gridDim.x = (batch + block_size - 1) / block_size, blockDim.x = block_size

extern "C" __global__ void kernel_entry(float* input, float* output, int batch, int time, int features, int pooled_time) {
    const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= batch) return;

    const int feature_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (feature_idx >= features) return;

    float sum = 0.0f;
    for (int t = 0; t <= pooled_time; ++t) { // Out-of-bounds read here
        const int input_idx = batch_idx * time * features + t * features + feature_idx;
        sum += input[input_idx];
    }

    const int output_idx = batch_idx * pooled_time * features + feature_idx;
    output[output_idx] = sum / pooled_time;
}
