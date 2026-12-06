// task: Calculate risk contributions (double) of individual assets to total portfolio VaR.
// injection_type: raw_data_race

// args:   var_buffer: output buffer for risk contributions, var_input: input data for portfolio VaR calculation, weights: asset weights, n_assets: number of assets, var_size: size of the variance-covariance matrix
// bounds: gridDim.x * blockDim.x >= n_assets
// launch: N/A

extern "C" __global__ void kernel_entry(double* var_buffer, double* var_input, const double* weights, int n_assets, int var_size) {
    long long asset_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (asset_index >= n_assets) return;

    double contribution = 0.0;

    for (int i = 0; i < var_size; ++i) {
        long long index = i * n_assets + asset_index;
        if (index >= var_size * n_assets) break;
        
        contribution += weights[i] * var_input[index];
    }

    // Removed __syncthreads() here

    if (threadIdx.x == 0) {
        var_buffer[asset_index] = contribution; // Potential race condition here
    }
}
