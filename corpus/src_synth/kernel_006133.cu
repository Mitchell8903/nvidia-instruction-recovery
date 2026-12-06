// task: Batched BN curve pairing computation.
// injection_type: waw_data_race

// args:   batch_size: number of curves in the batch, curve_points: number of points per curve, input_data: pointer to input data (batch_size * curve_points * 2), output_data: pointer to output data (batch_size * curve_points)
// bounds: batch_size > 0, curve_points > 0
// launch: grid size (1, 1, 1), block size (block_size_x, 1, 1)

extern "C" __global__ void kernel_entry(int batch_size, int curve_points, float* input_data, float* output_data) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id < static_cast<long long>(batch_size * curve_points)) {
        float x1 = input_data[2 * global_id];
        float y1 = input_data[2 * global_id + 1];
        
        // Perform BN curve pairing computation
        float output_value = x1 * x1 + y1 * y1; // Example operation
        
        // Vulnerability injection: remove the if (threadIdx.x == 0) guard and perform a plain non-atomic write
        output_data[global_id] = output_value;
    }
}
